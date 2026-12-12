"""
pipeline.py - Run the whole SCR fault detector.

  python src/pipeline.py train   --raw data/raw       --models models
  python src/pipeline.py analyse --raw data/test_raw  --models models --out reports/latest

`train` needs labels.csv and fault_log.csv (to pick healthy engines for tuning
the alarm limit and to train the diagnosis forest). `analyse` needs only
sensors.csv, as it would on real field data.
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd

import clean
import diagnose
import model
import monitor
import rules

CONFIRM_AFTER_H = 24


# ---------------------------------------------------------------- train

def train(raw_dir, model_dir, log=print):
    raw_dir, model_dir = Path(raw_dir), Path(model_dir)
    t = time.time()
    _, d15 = clean.run(raw_dir)
    log(f"Cleaned training fleet: {len(d15):,} steady 15-minute rows")

    bundle = model.train(d15)
    scale = monitor.hourly_scale(bundle["val_resid"])
    log(f"Healthy models trained. Validation MAE: NOx out {bundle['metrics']['nox']['val_mae']:.2f} ppm, "
        f"NH3 slip {bundle['metrics']['nh3']['val_mae']:.2f} ppm")

    hourly = monitor.add_z(monitor.hourly_residuals(model.predict(bundle, d15)), scale)
    fault_log = pd.read_csv(raw_dir / "fault_log.csv")
    healthy_units = fault_log.loc[fault_log["fault_type"] == "healthy", "unit_id"]
    h, peak = monitor.tune_h(hourly[hourly["unit_id"].isin(healthy_units)], monitor.K_DEFAULT)
    log(f"CUSUM limit h = {h} (highest healthy peak {peak:.1f} x 1.25)")

    labels = pd.read_csv(raw_dir / "labels.csv", parse_dates=["timestamp"])
    windows = diagnose.training_windows(hourly, labels, start=pd.Timestamp(bundle["healthy_end"]))
    clf, cv_acc = diagnose.train_forest(windows)
    log(f"Diagnosis forest: {len(windows)} labelled windows, GroupKFold accuracy {cv_acc:.1%}")

    bundle.pop("val_resid")
    bundle.update({"scale": scale, "k": monitor.K_DEFAULT, "h": h, "forest": clf,
                   "forest_cv_acc": cv_acc})
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_dir / "scr_models.joblib")
    (model_dir / "thresholds.json").write_text(json.dumps(
        {"k": monitor.K_DEFAULT, "h": h, "scale_nox": scale["nox"], "scale_nh3": scale["nh3"]}, indent=2))
    log(f"Saved to {model_dir}/ in {time.time() - t:.1f}s")
    return bundle


# ---------------------------------------------------------------- analyse

def _diagnose_at(unit, hourly_u, rule_alarms_u, t, clf):
    """Diagnosis at time t: a rule alarm already raised wins; otherwise the signature decides."""
    fired = rule_alarms_u[rule_alarms_u["alarm_time"] <= t]
    if len(fired):
        return {"rule_table": fired.iloc[0]["fault"], "forest": fired.iloc[0]["fault"], "confidence": 1.0}
    sig = diagnose.signature(hourly_u, t)
    if sig is None:
        return {"rule_table": "insufficient_data", "forest": "insufficient_data", "confidence": 0.0}
    rf, p = diagnose.forest_diagnosis(clf, sig)
    return {"rule_table": diagnose.rule_table(sig), "forest": rf, "confidence": round(p, 2)}


def analyse(raw_dir, model_dir, out_dir=None, log=print):
    bundle = joblib.load(Path(model_dir) / "scr_models.joblib")
    df5, d15 = clean.run(raw_dir)
    log(f"Loaded {df5['unit_id'].nunique()} units, {len(df5):,} samples")

    rule_alarms = rules.check_all(df5)
    hourly = monitor.add_z(monitor.hourly_residuals(model.predict(bundle, d15)), bundle["scale"])
    hourly = monitor.run_cusum(hourly, bundle["k"], bundle["h"])
    cusum_first = monitor.first_alarms(hourly)

    rows = []
    for unit in sorted(df5["unit_id"].astype(str).unique()):
        hu = hourly[hourly["unit_id"] == unit]
        ru = rule_alarms[rule_alarms["unit_id"].astype(str) == unit].sort_values("alarm_time")
        cu = cusum_first[cusum_first["unit_id"] == unit]
        times = []
        if len(ru):
            times.append((ru.iloc[0]["alarm_time"], "rule"))
        if len(cu):
            times.append((cu.iloc[0]["alarm_time"], "cusum"))
        g5 = df5[df5["unit_id"] == unit]
        running_h = float(g5["running"].sum()) * 5 / 60
        last_eff = hu["efficiency"].tail(24).median() if len(hu) else float("nan")
        row = {"unit_id": unit, "status": "OK", "alarm_time": pd.NaT, "alarm_source": "",
               "n_cusum_alarms": int(hu["alarm"].sum()) if len(hu) else 0,
               "running_hours": round(running_h, 1),
               "efficiency_last_24h": round(float(last_eff), 3) if pd.notna(last_eff) else None}
        if times:
            t_alarm, src = min(times)
            at = _diagnose_at(unit, hu, ru, t_alarm, bundle["forest"])
            row.update({"status": "ALARM", "alarm_time": t_alarm, "alarm_source": src,
                        "diag_rule_at_alarm": at["rule_table"], "diag_forest_at_alarm": at["forest"],
                        "confidence_at_alarm": at["confidence"]})
            t_conf = t_alarm + pd.Timedelta(hours=CONFIRM_AFTER_H)
            if g5["timestamp"].max() >= t_conf:
                c = _diagnose_at(unit, hu, ru, t_conf, bundle["forest"])
                row.update({"diag_rule_confirmed": c["rule_table"], "diag_forest_confirmed": c["forest"],
                            "confidence_confirmed": c["confidence"]})
        rows.append(row)
    summary = pd.DataFrame(rows)
    n_alarm = int((summary["status"] == "ALARM").sum())
    log(f"{n_alarm} of {len(summary)} units in alarm")

    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out / "alarms.csv", index=False)
        hourly.to_csv(out / "hourly_residuals.csv", index=False)
        log(f"Wrote {out}/alarms.csv and hourly_residuals.csv")
    return {"summary": summary, "hourly": hourly, "rule_alarms": rule_alarms, "bundle": bundle,
            "df5": df5, "d15": d15}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train", "analyse"])
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="reports/latest")
    ap.add_argument("--excel", action="store_true", help="also write an Excel report (analyse)")
    a = ap.parse_args()
    if a.command == "train":
        train(a.raw, a.models)
    else:
        res = analyse(a.raw, a.models, a.out)
        if a.excel:
            import report
            path = report.write_excel(res, Path(a.out) / "scr_report.xlsx")
            print(f"Wrote {path}")


if __name__ == "__main__":
    main()
