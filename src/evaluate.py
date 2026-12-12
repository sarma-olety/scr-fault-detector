"""
evaluate.py - Score the detector on a fleet it has never seen, and compare it
with an unsupervised Isolation Forest baseline.

  python src/evaluate.py --train-raw data/raw --test-raw data/test_raw --models models --out reports/evaluation

Metrics
  detection delay   hours from fault start to the first alarm, per fault type
  false alarms      alarms on healthy engines, or before a fault started, per 1,000 running hours
  missed faults     faulty engines that never alarmed
  diagnosis         correct fault type at the alarm and 24 h later (rule table and random forest)
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

import clean  # noqa: E402
import pipeline  # noqa: E402
import report  # noqa: E402

FAULT_ORDER = ["catalyst_ageing", "dosing_blockage", "nox_sensor_drift", "temp_sensor_stuck"]
IF_FEATURES = ["efficiency", "nh3_slip_ppm", "nox_out_ppm", "nox_in_ppm", "t_scr_in_c", "load_pct"]
IF_PERSIST_H = 3


# ---------------------------------------------------------------- baseline

def hourly_raw(d15):
    parts = []
    for unit, g in d15.groupby("unit_id", observed=True, sort=True):
        h = g.set_index("timestamp")[IF_FEATURES].resample("1h").mean().dropna()
        h.insert(0, "unit_id", str(unit))
        parts.append(h.reset_index())
    return pd.concat(parts, ignore_index=True)


def isolation_forest_baseline(train_d15, train_log, healthy_end, test_d15):
    """Fit on the healthy period; set the limit so healthy training engines never alarm.
    An alarm needs IF_PERSIST_H anomalous hours in a row (the same idea as the rules)."""
    tr = hourly_raw(train_d15)
    fit = tr[tr["timestamp"] < healthy_end]
    iso = IsolationForest(n_estimators=300, random_state=0).fit(fit[IF_FEATURES])

    def persistent_score(h):
        h = h.sort_values(["unit_id", "timestamp"]).copy()
        h["score"] = iso.score_samples(h[IF_FEATURES])
        h["score_run"] = h.groupby("unit_id")["score"].transform(
            lambda s: s.rolling(IF_PERSIST_H, min_periods=IF_PERSIST_H).max())
        return h

    healthy = train_log.loc[train_log["fault_type"] == "healthy", "unit_id"]
    trs = persistent_score(tr[tr["unit_id"].isin(healthy)])
    limit = float(trs["score_run"].min()) - 0.005
    te = persistent_score(hourly_raw(test_d15))
    te["alarm"] = te["score_run"] < limit
    first = te[te["alarm"]].groupby("unit_id")["timestamp"].min().rename("if_alarm_time").reset_index()
    events = te[te["alarm"]].groupby("unit_id").size().rename("if_alarm_hours").reset_index()
    return first.merge(events, on="unit_id", how="outer"), limit


# ---------------------------------------------------------------- metrics

def alarm_events_before(result, unit, t_limit):
    """Number of alarms (CUSUM events + rule alarms) for a unit strictly before t_limit."""
    h = result["hourly"]
    n = int(h[(h["unit_id"] == unit) & h["alarm"] & (h["timestamp"] < t_limit)].shape[0])
    r = result["rule_alarms"]
    n += int(((r["unit_id"].astype(str) == unit) & (r["alarm_time"] < t_limit)).sum())
    return n


def running_hours_before(df5, unit, t_limit):
    g = df5[(df5["unit_id"].astype(str) == unit) & (df5["timestamp"] < t_limit)]
    return float(g["running"].sum()) * 5 / 60


def evaluate(train_raw, test_raw, model_dir, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = pipeline.analyse(test_raw, model_dir, out, log=lambda *_: None)
    s = res["summary"]
    log = pd.read_csv(Path(test_raw) / "fault_log.csv", parse_dates=["fault_start", "fully_developed"])
    ev = s.merge(log, on="unit_id")
    end = res["df5"]["timestamp"].max() + pd.Timedelta(minutes=5)

    # false alarms: everything on healthy units, and anything before the fault on faulty units
    fa_events, fa_hours = 0, 0.0
    for _, r in ev.iterrows():
        t_lim = r["fault_start"] if r["fault_type"] != "healthy" else end
        fa_events += alarm_events_before(res, r["unit_id"], t_lim)
        fa_hours += running_hours_before(res["df5"], r["unit_id"], t_lim)

    faulty = ev[ev["fault_type"] != "healthy"].copy()
    faulty["detected"] = faulty["alarm_time"].notna() & (faulty["alarm_time"] >= faulty["fault_start"])
    faulty["delay_h"] = (faulty["alarm_time"] - faulty["fault_start"]).dt.total_seconds() / 3600

    # baseline
    _, train_d15 = clean.run(train_raw)
    train_log = pd.read_csv(Path(train_raw) / "fault_log.csv")
    base, if_limit = isolation_forest_baseline(train_d15, train_log,
                                               pd.Timestamp(res["bundle"]["healthy_end"]), res["d15"])
    faulty = faulty.merge(base, on="unit_id", how="left")
    faulty["if_delay_h"] = (faulty["if_alarm_time"] - faulty["fault_start"]).dt.total_seconds() / 3600
    healthy_units = ev.loc[ev["fault_type"] == "healthy", "unit_id"]
    if_fa_healthy = int(base[base["unit_id"].isin(healthy_units)]["if_alarm_hours"].fillna(0).sum())
    healthy_hours = sum(running_hours_before(res["df5"], u, end) for u in healthy_units)

    det = (faulty.groupby("fault_type")
           .agg(engines=("unit_id", "size"), detected=("detected", "sum"),
                mean_delay_h=("delay_h", "mean"), min_delay_h=("delay_h", "min"),
                max_delay_h=("delay_h", "max"), if_detected=("if_alarm_time", "count"),
                if_mean_delay_h=("if_delay_h", "mean"))
           .reindex(FAULT_ORDER).round(1))

    def acc(col):
        d = faulty[faulty["detected"] & faulty[col].notna()]
        return float((d[col] == d["fault_type"]).mean()), int(len(d))

    diag = {c: acc(c) for c in ["diag_rule_at_alarm", "diag_forest_at_alarm",
                                "diag_rule_confirmed", "diag_forest_confirmed"]}

    metrics = {
        "test_engines": int(len(ev)), "faulty_engines": int(len(faulty)),
        "detected": int(faulty["detected"].sum()), "missed": int((~faulty["detected"]).sum()),
        "false_alarm_events": fa_events, "false_alarm_running_hours": round(fa_hours, 1),
        "false_alarms_per_1000h": round(1000 * fa_events / fa_hours, 3),
        "mean_delay_h_all": round(float(faulty.loc[faulty["detected"], "delay_h"].mean()), 1),
        "diagnosis_accuracy": {k: {"accuracy": round(v[0], 3), "n": v[1]} for k, v in diag.items()},
        "cusum_h": res["bundle"]["h"], "forest_cv_accuracy_train": round(res["bundle"]["forest_cv_acc"], 3),
        "healthy_model_val_mae_ppm": {k: round(v["val_mae"], 2) for k, v in res["bundle"]["metrics"].items()},
        "isolation_forest": {
            "limit": round(if_limit, 4),
            "detected": int(faulty["if_alarm_time"].notna().sum()),
            "mean_delay_h": round(float(faulty["if_delay_h"].mean()), 1),
            "alarm_hours_on_healthy": if_fa_healthy,
            "false_alarm_hours_per_1000h_healthy": round(1000 * if_fa_healthy / healthy_hours, 2),
        },
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    faulty.to_csv(out / "per_engine.csv", index=False)
    det.to_csv(out / "detection_by_fault.csv")

    _plot_delays(faulty, out / "detection_delay.png")
    _plot_confusion(faulty, out / "confusion_confirmed.png")
    for ft in FAULT_ORDER:   # one example figure per fault type
        r = faulty[(faulty["fault_type"] == ft) & faulty["detected"]].head(1)
        if len(r):
            fig = report.unit_figure(res["hourly"], r.iloc[0]["unit_id"], r.iloc[0], res["bundle"]["h"])
            fig.savefig(out / f"example_{ft}.png")
    h0 = ev[ev["fault_type"] == "healthy"].head(1)
    if len(h0):
        report.unit_figure(res["hourly"], h0.iloc[0]["unit_id"], h0.iloc[0],
                           res["bundle"]["h"]).savefig(out / "example_healthy.png")
    (out / "results.md").write_text(_markdown(metrics, det, faulty))
    return metrics, det, faulty


def _plot_delays(faulty, path):
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=110)
    names = [report.pretty(f) for f in FAULT_ORDER]
    for i, ft in enumerate(FAULT_ORDER):
        d = faulty[faulty["fault_type"] == ft]
        ax.scatter(d["delay_h"], [i + 0.12] * len(d), color="#2b6cb0", s=40,
                   label="Healthy model + CUSUM / rules" if i == 0 else None, zorder=3)
        ax.scatter(d["if_delay_h"], [i - 0.12] * len(d), color="#c05621", marker="s", s=34,
                   label="Isolation Forest baseline" if i == 0 else None, zorder=3)
    ax.set_yticks(range(len(FAULT_ORDER)), names)
    ax.set_xlabel("hours from fault start to first alarm (unseen fleet)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_xlim(left=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_confusion(faulty, path):
    d = faulty[faulty["detected"]]
    labels = FAULT_ORDER
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=110)
    for ax, col, title in [(axes[0], "diag_rule_at_alarm", "Rule table, at alarm"),
                           (axes[1], "diag_rule_confirmed", "Rule table, 24 h later")]:
        dd = d[d[col].notna()]
        cm = confusion_matrix(dd["fault_type"], dd[col], labels=labels)
        ax.imshow(cm, cmap="Blues")
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        short = ["Ageing", "Blockage", "NOx drift", "Temp stuck"]
        ax.set_xticks(range(len(labels)), short, rotation=30)
        ax.set_yticks(range(len(labels)), short)
        ax.set_xlabel("diagnosed")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("true fault")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _markdown(m, det, faulty):
    lines = ["| Fault | Engines | Detected | Mean delay (h) | Range (h) | Isolation Forest detected | IF mean delay (h) |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for ft, r in det.iterrows():
        lines.append(f"| {report.pretty(ft)} | {int(r.engines)} | {int(r.detected)} | {r.mean_delay_h:.1f} | "
                     f"{r.min_delay_h:.1f}–{r.max_delay_h:.1f} | {int(r.if_detected)} | "
                     f"{'' if pd.isna(r.if_mean_delay_h) else f'{r.if_mean_delay_h:.1f}'} |")
    da = m["diagnosis_accuracy"]
    lines += ["", f"False alarms: {m['false_alarm_events']} in {m['false_alarm_running_hours']:,} running hours "
              f"({m['false_alarms_per_1000h']} per 1,000 h). Missed faults: {m['missed']} of {m['faulty_engines']}.",
              "", "| Diagnosis | At alarm | 24 h after alarm |", "| --- | --- | --- |",
              f"| Rule table | {da['diag_rule_at_alarm']['accuracy']:.0%} | {da['diag_rule_confirmed']['accuracy']:.0%} |",
              f"| Random forest | {da['diag_forest_at_alarm']['accuracy']:.0%} | {da['diag_forest_confirmed']['accuracy']:.0%} |"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-raw", default="data/raw")
    ap.add_argument("--test-raw", default="data/test_raw")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="reports/evaluation")
    a = ap.parse_args()
    m, det, _ = evaluate(a.train_raw, a.test_raw, a.models, a.out)
    print(json.dumps(m, indent=2))
    print(det.to_string())


if __name__ == "__main__":
    main()
