"""
diagnose.py - Name the likely fault behind an alarm.

The signature is computed from the hourly residuals in a window (default 24 h)
before the moment of diagnosis:

  nox_z_mean   how far outlet NOx sits above the healthy expectation
  nh3_z_mean   ...and ammonia slip            (ageing: up, blockage: down)
  nox_z_slope  how fast the NOx residual grows (blockage develops fastest)
  removed_corr correlation of the NOx residual with the NOx the healthy
               catalyst should remove. A blocked doser loses a *fraction* of
               that removal, so its residual follows it; a drifting sensor
               adds a *constant* offset, so it does not.

Two diagnosers are compared: a hand-written rule table and a random forest
trained on labelled windows from the training fleet.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict

SIG_FEATURES = ["nox_z_mean", "nh3_z_mean", "nox_z_slope", "nh3_z_slope", "removed_corr", "eff_mean"]
FAULT_CLASSES = ["catalyst_ageing", "dosing_blockage", "nox_sensor_drift"]
WINDOW_H = 24
MIN_POINTS = 6


def _slope(y):
    if len(y) < 3:
        return 0.0
    x = np.arange(len(y), dtype=float)
    return float(np.polyfit(x, y, 1)[0])


def signature(unit_hourly, t_end, hours=WINDOW_H):
    """Signature of one unit over (t_end - hours, t_end]. None if too little data."""
    w = unit_hourly[(unit_hourly["timestamp"] > t_end - pd.Timedelta(hours=hours))
                    & (unit_hourly["timestamp"] <= t_end)]
    if len(w) < MIN_POINTS:
        return None
    corr = w["nox_resid"].corr(w["removed_pred"])
    return {
        "nox_z_mean": float(w["nox_z"].mean()),
        "nh3_z_mean": float(w["nh3_z"].mean()),
        "nox_z_slope": _slope(w["nox_z"].to_numpy()),
        "nh3_z_slope": _slope(w["nh3_z"].to_numpy()),
        "removed_corr": 0.0 if pd.isna(corr) else float(corr),
        "eff_mean": float(w["efficiency"].mean()),
    }


def rule_table(sig):
    """Hand-written diagnosis from the physics of each fault."""
    if sig["nh3_z_mean"] > 1.0:
        return "catalyst_ageing"          # less NOx converted, more ammonia left over
    if sig["nh3_z_mean"] < -1.0 or sig["removed_corr"] > 0.5:
        return "dosing_blockage"          # too little ammonia: residual tracks lost removal
    return "nox_sensor_drift"             # constant offset, ammonia unchanged


def training_windows(hourly, labels_hourly, start, step_h=6, exclude=("temp_sensor_stuck",)):
    """Labelled signatures every step_h hours after `start`, for training the forest."""
    rows = []
    for unit, g in hourly.groupby("unit_id"):
        lab = labels_hourly[labels_hourly["unit_id"] == unit].set_index("timestamp")["gt_fault"]
        if set(lab.unique()) & set(exclude):
            continue
        for t_end in pd.date_range(start, g["timestamp"].max(), freq=f"{step_h}h"):
            sig = signature(g, t_end)
            if sig is None or t_end not in lab.index:
                continue
            rows.append(sig | {"unit_id": unit, "t_end": t_end, "label": lab.loc[t_end]})
    return pd.DataFrame(rows)


def train_forest(windows, seed=0):
    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                 random_state=seed)
    X, y, groups = windows[SIG_FEATURES], windows["label"], windows["unit_id"]
    cv_pred = cross_val_predict(clf, X, y, groups=groups, cv=GroupKFold(n_splits=5))
    cv_acc = float((cv_pred == y).mean())
    clf.fit(X, y)
    return clf, cv_acc


def forest_diagnosis(clf, sig):
    """Most likely *fault* class (an alarm has already fired, so 'healthy' is skipped)."""
    proba = clf.predict_proba(pd.DataFrame([sig])[SIG_FEATURES])[0]
    ranked = sorted(zip(clf.classes_, proba), key=lambda p: -p[1])
    for cls, p in ranked:
        if cls != "healthy":
            return cls, float(p)
    return ranked[0][0], float(ranked[0][1])
