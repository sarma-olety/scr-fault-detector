"""
rules.py - Physics and plausibility checks that need no model.

Each rule returns a boolean Series aligned with the 5-minute cleaned data.
An alarm is raised only when a rule holds continuously for PERSIST samples,
so single noisy readings never trigger it.
"""

import pandas as pd

WINDOW = 24            # 2 hours of 5-minute samples
PERSIST = 12           # rule must hold for 1 hour before it alarms
STUCK_STD_C = 0.5      # a live temperature sensor has noise well above this
LOAD_RANGE_PCT = 15.0  # ...and the load must have actually moved in the window

RANGES = {             # physically possible limits
    "t_scr_in_c": (-30, 700),
    "nox_in_ppm": (0, 3000),
    "nox_out_ppm": (0, 3000),
    "nh3_slip_ppm": (0, 500),
    "exhaust_flow_kg_h": (0, 20000),
}


def stuck_temperature(g):
    """Temperature barely changes over 2 h although the load moved a lot."""
    t_std = g["t_scr_in_c"].rolling(WINDOW, min_periods=WINDOW // 2).std()
    load = g["load_pct"].rolling(WINDOW, min_periods=WINDOW // 2)
    load_range = load.max() - load.min()
    return (t_std < STUCK_STD_C) & (load_range > LOAD_RANGE_PCT)


def nox_out_above_in(g):
    """With dosing active and a warm catalyst, outlet NOx above inlet NOx is impossible."""
    active = (g["running"] == 1) & g["warm"] & (g["def_dose_cmd_g_h"] > 0)
    return active & (g["nox_out_ppm"] > 1.1 * g["nox_in_ppm"] + 20)


def out_of_range(g):
    bad = pd.Series(False, index=g.index)
    for col, (lo, hi) in RANGES.items():
        v = g[col]
        bad |= v.notna() & ((v < lo) | (v > hi))
    return bad


RULES = {
    "temp_sensor_stuck": stuck_temperature,
    "nox_sensor_implausible": nox_out_above_in,
    "value_out_of_range": out_of_range,
}


def persistent(flag, n=PERSIST):
    """True where `flag` has been True for the last n samples in a row."""
    return flag.astype(int).rolling(n, min_periods=n).sum() == n


def check_unit(g):
    """First alarm time per rule for one unit. Returns a list of dicts."""
    alarms = []
    for name, rule in RULES.items():
        hit = persistent(rule(g).fillna(False))
        if hit.any():
            first = hit.idxmax()
            alarms.append({"unit_id": g["unit_id"].iloc[0], "source": "rule", "fault": name,
                           "alarm_time": g.loc[first, "timestamp"]})
    return alarms


def check_all(df5):
    alarms = []
    for _, g in df5.groupby("unit_id", observed=True, sort=True):
        alarms.extend(check_unit(g))
    return pd.DataFrame(alarms, columns=["unit_id", "source", "fault", "alarm_time"])
