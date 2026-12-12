"""Unit tests: run with `pytest` from the project root."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import clean  # noqa: E402
import monitor  # noqa: E402
import rules  # noqa: E402


def make_unit(n=200, stuck_from=None, seed=0):
    """A small synthetic unit: load steps every 2 h, temperature follows load with noise."""
    rng = np.random.default_rng(seed)
    load = np.repeat([30, 80, 50, 100, 40] * 10, 24)[:n].astype(float)
    temp = 200 + 3.2 * load + rng.normal(0, 2, n)
    if stuck_from is not None:
        temp[stuck_from:] = temp[stuck_from]
    nox_in = 500 + 6 * load
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="5min"),
        "unit_id": "T1", "running": 1, "load_pct": load,
        "def_dose_cmd_g_h": 1000.0, "t_scr_in_c": temp,
        "nox_in_ppm": nox_in, "nox_out_ppm": nox_in * 0.06,
        "nh3_slip_ppm": 4.0, "exhaust_flow_kg_h": 800 + 60 * load,
    })


def test_fill_short_gaps_fills_short_and_keeps_long():
    s = pd.Series([1.0, np.nan, np.nan, 4.0, np.nan, np.nan, np.nan, np.nan, 9.0])
    out = clean.fill_short_gaps(s, max_len=3)
    assert out[1] == 2.0 and out[2] == 3.0          # 2-sample gap interpolated
    assert out[4:8].isna().all()                     # 4-sample gap left alone


def test_stuck_sensor_rule_fires():
    g = clean.clean_unit(make_unit(stuck_from=60))
    alarms = rules.check_unit(g)
    assert [a["fault"] for a in alarms] == ["temp_sensor_stuck"]
    assert alarms[0]["alarm_time"] > g["timestamp"].iloc[60]


def test_healthy_unit_raises_no_rule_alarm():
    g = clean.clean_unit(make_unit())
    assert rules.check_unit(g) == []


def test_persistent_needs_consecutive_hits():
    flag = pd.Series([True] * 5 + [False] + [True] * 12)
    hit = rules.persistent(flag, n=12)
    assert not hit[:17].any() and hit.iloc[17]


def test_cusum_alarms_on_shift_and_resets():
    z = pd.Series([0.0] * 50 + [2.0] * 20)
    stat, alarm = monitor.cusum(z.to_numpy(), k=0.5, h=5.0)
    assert not alarm[:50].any()
    assert alarm[50:].any()
    first = int(np.argmax(alarm))
    assert stat[first + 1] < stat[first]             # statistic resets after an alarm
