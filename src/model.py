"""
model.py - Normal-behaviour ("healthy") models.

Two gradient-boosting regressors learn what a healthy SCR system does:
  * outlet NOx  (nox_out_ppm)  from operating conditions
  * ammonia slip (nh3_slip_ppm) from operating conditions
They are trained only on the first days of operation, when every engine is
assumed healthy (commissioning period). Later, the gap between what a sensor
reads and what the healthy model expects (the residual) reveals faults.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

FEATURES = ["nox_in_ppm", "t_scr_in_c", "t_mean_1h", "exhaust_flow_kg_h", "load_pct", "def_dose_cmd_g_h"]
TARGETS = {"nox": "nox_out_ppm", "nh3": "nh3_slip_ppm"}
TRAIN_DAYS = 7
VAL_DAYS = 1


def split_healthy_period(df15, train_days=TRAIN_DAYS, val_days=VAL_DAYS):
    """Days [0, train_days - val_days) for fitting, the last val_days for validation."""
    t0 = df15["timestamp"].min()
    fit_end = t0 + pd.Timedelta(days=train_days - val_days)
    val_end = t0 + pd.Timedelta(days=train_days)
    fit = df15[df15["timestamp"] < fit_end]
    val = df15[(df15["timestamp"] >= fit_end) & (df15["timestamp"] < val_end)]
    return fit, val, val_end


def train(df15, seed=0):
    fit, val, healthy_end = split_healthy_period(df15)
    models, metrics, val_resid = {}, {}, {}
    for key, target in TARGETS.items():
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=seed)
        m.fit(fit[FEATURES], fit[target])
        pred = m.predict(val[FEATURES])
        resid = val[target].to_numpy() - pred
        models[key] = m
        val_resid[key] = pd.DataFrame({"timestamp": val["timestamp"].to_numpy(),
                                       "unit_id": val["unit_id"].to_numpy(), "resid": resid})
        metrics[key] = {"val_mae": float(mean_absolute_error(val[target], pred)),
                        "val_resid_std": float(np.std(resid)),
                        "target_mean": float(val[target].mean())}
    return {"models": models, "features": FEATURES, "healthy_end": str(healthy_end),
            "metrics": metrics, "val_resid": val_resid}


def predict(bundle, df15):
    """Add predicted and residual columns for each target."""
    out = df15.copy()
    for key, target in TARGETS.items():
        out[f"{key}_pred"] = bundle["models"][key].predict(out[bundle["features"]])
        out[f"{key}_resid"] = out[target] - out[f"{key}_pred"]
    return out
