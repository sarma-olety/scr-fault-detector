"""
monitor.py - Turn residuals into alarms.

Residuals are averaged per hour and scaled by how much they vary on healthy
data (a z-score). A one-sided CUSUM chart then adds up small, persistent
positive shifts in outlet NOx that a fixed threshold would miss:

    S_t = max(0, S_{t-1} + z_t - k);   alarm when S_t > h, then S resets to 0

k is the drift allowance (shifts smaller than k are ignored) and h the
decision limit. h is tuned on healthy engines to keep false alarms rare.
"""

import numpy as np
import pandas as pd

K_DEFAULT = 0.5


def hourly_residuals(pred15):
    """Hourly mean residuals per unit (only hours with steady data)."""
    pred15 = pred15.assign(removed_pred=pred15["nox_in_ppm"] - pred15["nox_pred"])
    cols = ["nox_resid", "nh3_resid", "efficiency", "nox_in_ppm", "nox_out_ppm", "nox_pred",
            "removed_pred", "nh3_slip_ppm", "t_scr_in_c"]
    parts = []
    for unit, g in pred15.groupby("unit_id", observed=True, sort=True):
        h = g.set_index("timestamp")[cols].resample("1h").mean().dropna(subset=["nox_resid"])
        h.insert(0, "unit_id", unit)
        parts.append(h.reset_index())
    out = pd.concat(parts, ignore_index=True)
    out["unit_id"] = out["unit_id"].astype(str)
    return out


def hourly_scale(val_resid):
    """Std of hourly-mean residuals on healthy validation data, per target."""
    scale = {}
    for key, df in val_resid.items():
        h = (df.set_index("timestamp").groupby("unit_id")["resid"]
             .resample("1h").mean().dropna())
        scale[key] = float(h.std())
    return scale


def add_z(hourly, scale):
    hourly = hourly.copy()
    hourly["nox_z"] = hourly["nox_resid"] / scale["nox"]
    hourly["nh3_z"] = hourly["nh3_resid"] / scale["nh3"]
    return hourly


def cusum(z, k=K_DEFAULT, h=np.inf):
    """One-sided upper CUSUM. Returns (statistic, alarm flags). O(n)."""
    stat = np.zeros(len(z))
    alarm = np.zeros(len(z), dtype=bool)
    s = 0.0
    for i, zi in enumerate(z):
        s = max(0.0, s + zi - k)
        if s > h:
            alarm[i] = True
            stat[i] = s
            s = 0.0
        else:
            stat[i] = s
    return stat, alarm


def run_cusum(hourly, k, h):
    """Add CUSUM statistic and alarm flags per unit."""
    hourly = hourly.sort_values(["unit_id", "timestamp"]).copy()
    stats, alarms = [], []
    for _, g in hourly.groupby("unit_id", sort=False):
        s, a = cusum(g["nox_z"].to_numpy(), k, h)
        stats.append(pd.Series(s, index=g.index))
        alarms.append(pd.Series(a, index=g.index))
    hourly["cusum"] = pd.concat(stats)
    hourly["alarm"] = pd.concat(alarms)
    return hourly


def tune_h(hourly_healthy, k=K_DEFAULT, margin=1.25):
    """Decision limit = margin x the highest CUSUM peak seen on healthy engines."""
    peak = 0.0
    for _, g in hourly_healthy.groupby("unit_id"):
        s, _ = cusum(g.sort_values("timestamp")["nox_z"].to_numpy(), k)
        peak = max(peak, float(s.max()))
    return round(margin * peak, 2), peak


def first_alarms(hourly):
    a = hourly[hourly["alarm"]].groupby("unit_id")["timestamp"].min().rename("alarm_time")
    return a.reset_index()
