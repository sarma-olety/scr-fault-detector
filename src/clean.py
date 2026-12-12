"""
clean.py - Load raw SCR sensor data, fix gaps, flag usable operating points, resample.

Two outputs per run:
  * 5-minute cleaned data (used by the rule checks, which need full resolution)
  * 15-minute means of steady, warm operation (used by the healthy model)
"""

from pathlib import Path

import numpy as np
import pandas as pd

SENSOR_COLS = ["t_scr_in_c", "nox_in_ppm", "nox_out_ppm", "nh3_slip_ppm", "exhaust_flow_kg_h"]
NUMERIC_COLS = ["running", "load_pct", "def_dose_cmd_g_h"] + SENSOR_COLS

# operating window in which the catalyst should work well
WARM_MIN_C, WARM_MAX_C = 250.0, 480.0
MAX_LOAD_STEP = 10.0      # % load change over the last 15 minutes still counted as "steady"
SHORT_GAP_SAMPLES = 3     # gaps of up to 3 samples (15 min at 5-min data) are interpolated


def load_sensors(path):
    """Read sensors.csv with only the columns we need and compact dtypes."""
    df = pd.read_csv(
        path,
        usecols=["timestamp", "unit_id"] + NUMERIC_COLS,
        parse_dates=["timestamp"],
        dtype={c: "float32" for c in NUMERIC_COLS} | {"unit_id": "category"},
    )
    return df.sort_values(["unit_id", "timestamp"], kind="stable").reset_index(drop=True)


def fill_short_gaps(s, max_len=SHORT_GAP_SAMPLES):
    """Linearly interpolate runs of NaN no longer than max_len; leave longer runs as NaN.
    O(n): one pass to label NaN runs, one groupby to measure them."""
    isna = s.isna()
    if not isna.any():
        return s
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    filled = s.interpolate(limit_area="inside")
    return s.where(~isna | (run_len > max_len), filled)


def clean_unit(df):
    """Clean one unit's time series (already sorted by time)."""
    df = df.copy()
    for col in SENSOR_COLS:
        df[col] = fill_short_gaps(df[col])

    samples_15min = 3
    df["load_step"] = df["load_pct"].diff(samples_15min).abs()
    df["t_mean_1h"] = df["t_scr_in_c"].rolling(12, min_periods=6).mean()
    df["warm"] = df["t_scr_in_c"].between(WARM_MIN_C, WARM_MAX_C)
    df["steady"] = (df["running"] == 1) & df["warm"] & (df["load_step"] <= MAX_LOAD_STEP) \
        & df[SENSOR_COLS].notna().all(axis=1) & (df["def_dose_cmd_g_h"] > 0)
    df["efficiency"] = np.where(
        df["steady"] & (df["nox_in_ppm"] > 0), 1.0 - df["nox_out_ppm"] / df["nox_in_ppm"], np.nan)
    return df


def clean(df):
    """Clean every unit. Returns 5-minute data with flags added."""
    parts = [clean_unit(g) for _, g in df.groupby("unit_id", observed=True, sort=True)]
    return pd.concat(parts, ignore_index=True)


def resample_steady(df5, rule="15min"):
    """15-minute means of steady operation only. A 15-minute bucket is kept only
    if every sample in it was steady, so the model never sees transients."""
    cols = ["load_pct", "def_dose_cmd_g_h", "t_mean_1h", "efficiency"] + SENSOR_COLS
    out = []
    for unit, g in df5.groupby("unit_id", observed=True, sort=True):
        g = g.set_index("timestamp")
        means = g.loc[g["steady"], cols].resample(rule).mean()
        share = g["steady"].astype(float).resample(rule).mean()
        means = means[share.reindex(means.index) == 1.0].dropna()
        means.insert(0, "unit_id", unit)
        out.append(means.reset_index())
    res = pd.concat(out, ignore_index=True)
    res["unit_id"] = res["unit_id"].astype("category")
    return res


def run(raw_dir, processed_dir=None):
    df5 = clean(load_sensors(Path(raw_dir) / "sensors.csv"))
    df15 = resample_steady(df5)
    if processed_dir:
        p = Path(processed_dir)
        p.mkdir(parents=True, exist_ok=True)
        df5.to_parquet(p / "clean_5min.parquet", index=False)
        df15.to_parquet(p / "steady_15min.parquet", index=False)
    return df5, df15


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    d5, d15 = run(a.raw, a.out)
    print(f"5-min rows: {len(d5):,}  steady 15-min rows: {len(d15):,}")
