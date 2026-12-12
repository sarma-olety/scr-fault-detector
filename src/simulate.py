"""
simulate.py - Synthetic SCR (selective catalytic reduction) fleet data generator.

Generates time-stamped sensor data for a fleet of diesel engines fitted with an
SCR after-treatment system, with four injected fault types. The physics is
deliberately simplified: it is realistic enough to practise condition
monitoring and fault diagnosis, not to design a real SCR system. Always describe
the data as "simulated" on your resume and in interviews.

Outputs (in --out, default data/raw):
  sensors.csv    one row per unit per sample: what a real monitoring system sees
  labels.csv     ground truth per row (fault type and severity 0-1): use ONLY to
                 evaluate your detector, never as a model input
  fault_log.csv  one row per unit: which fault, when it starts, when it is fully developed

Usage:
  python src/simulate.py                      # 20 units, 30 days, 5-minute samples
  python src/simulate.py --units 40 --days 60 --freq 1 --seed 7
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FAULTS = ["catalyst_ageing", "dosing_blockage", "nox_sensor_drift", "temp_sensor_stuck"]

# ---------------------------------------------------------------- physics helpers

def catalyst_efficiency(temp_c, ageing):
    """Peak NOx conversion of the catalyst at a given temperature.
    Low below ~200 C (light-off), best around 300-450 C, falling above ~480 C.
    `ageing` (0-1) reduces the peak."""
    light_off = 1.0 / (1.0 + np.exp(-(temp_c - 230.0) / 18.0))
    high_temp_loss = 1.0 / (1.0 + np.exp((temp_c - 520.0) / 25.0))
    return 0.95 * (1.0 - ageing) * light_off * high_temp_loss


def def_grams_for_nh3(nh3_mol_per_h):
    """DEF (32.5% urea) mass flow in g/h that releases the given NH3 flow.
    One urea molecule (60 g/mol) gives two NH3."""
    return nh3_mol_per_h / 2.0 * 60.0 / 0.325


# ---------------------------------------------------------------- one unit

def simulate_unit(unit_id, n_steps, dt_min, rng, fault, fault_start, ramp_steps):
    # --- load profile: blocks of 30 min to 6 h at a random level, sometimes switched off
    load = np.empty(n_steps)
    i = 0
    while i < n_steps:
        block = int(rng.integers(30, 360) / dt_min) + 1
        level = 0.0 if rng.random() < 0.15 else rng.choice([25, 40, 55, 70, 85, 100])
        load[i:i + block] = level
        i += block
    running = load > 0
    load = np.where(running, np.clip(load + rng.normal(0, 3, n_steps), 10, 100), 0.0)

    # --- exhaust temperature at the SCR inlet: first-order lag towards a load-dependent target
    target = np.where(running, 200.0 + 3.2 * load, 40.0)
    tau = np.where(running, 20.0, 60.0)              # minutes: heats faster than it cools
    alpha = 1.0 - np.exp(-dt_min / tau)
    temp = np.empty(n_steps)
    temp[0] = 40.0
    for k in range(1, n_steps):
        temp[k] = temp[k - 1] + alpha[k] * (target[k] - temp[k - 1])

    flow = np.where(running, 800.0 + 60.0 * load, 0.0)                   # kg/h
    nox_in = np.where(running, 500.0 + 6.0 * load + rng.normal(0, 15, n_steps), 0.0)  # ppm

    # --- fault severity: 0 before the fault, ramps linearly to 1
    steps = np.arange(n_steps)
    if fault == "healthy":
        sev = np.zeros(n_steps)
    else:
        sev = np.clip((steps - fault_start) / max(ramp_steps, 1), 0.0, 1.0)

    ageing = 0.35 * sev if fault == "catalyst_ageing" else np.zeros(n_steps)
    blockage = 0.60 * sev if fault == "dosing_blockage" else np.zeros(n_steps)

    # --- dosing controller (feed-forward, target ammonia-to-NOx ratio 1.0, enabled above 200 C)
    exhaust_mol = flow * 1000.0 / 29.0                                   # mol/h
    nox_mol = nox_in * 1e-6 * exhaust_mol
    dosing_on = running & (temp >= 200.0)
    dose_cmd = np.where(dosing_on, def_grams_for_nh3(1.0 * nox_mol), 0.0)  # g/h DEF commanded
    anr_actual = np.where(dosing_on, 1.0 * (1.0 - blockage), 0.0)

    # --- chemistry: conversion limited by catalyst and by the ammonia actually delivered
    eff = catalyst_efficiency(temp, ageing) * np.minimum(anr_actual, 1.0)
    nox_out_true = nox_in * (1.0 - eff)
    nh3_slip = np.maximum(anr_actual * nox_in - eff * nox_in, 0.0) * 0.08   # ppm, most oxidised

    # --- sensors: noise, then sensor faults
    t_meas = temp + rng.normal(0, 2.0, n_steps)
    nox_in_meas = nox_in * (1 + rng.normal(0, 0.015, n_steps)) + rng.normal(0, 3, n_steps)
    nox_out_meas = nox_out_true * (1 + rng.normal(0, 0.015, n_steps)) + rng.normal(0, 3, n_steps)
    nh3_meas = nh3_slip + rng.normal(0, 0.5, n_steps)
    flow_meas = flow * (1 + rng.normal(0, 0.01, n_steps))

    if fault == "nox_sensor_drift":
        nox_out_meas = nox_out_meas + 45.0 * sev        # reads up to 45 ppm too high
    if fault == "temp_sensor_stuck":
        stuck = steps >= fault_start
        t_meas = np.where(stuck, t_meas[fault_start], t_meas)

    # engine off: emissions sensors read ~0
    off = ~running
    for arr in (nox_in_meas, nox_out_meas, nh3_meas, flow_meas):
        arr[off] = 0.0
    nox_in_meas = np.clip(nox_in_meas, 0, None)
    nox_out_meas = np.clip(nox_out_meas, 0, None)
    nh3_meas = np.clip(nh3_meas, 0, None)

    df = pd.DataFrame({
        "unit_id": unit_id,
        "running": running.astype(int),
        "load_pct": load.round(1),
        "exhaust_flow_kg_h": flow_meas.round(0),
        "t_scr_in_c": t_meas.round(1),
        "nox_in_ppm": nox_in_meas.round(1),
        "nox_out_ppm": nox_out_meas.round(1),
        "nh3_slip_ppm": nh3_meas.round(2),
        "def_dose_cmd_g_h": dose_cmd.round(0),
    })

    # --- data-quality problems to clean: ~0.3% random gaps, plus one comms outage of 2-6 h
    sensor_cols = ["t_scr_in_c", "nox_in_ppm", "nox_out_ppm", "nh3_slip_ppm", "exhaust_flow_kg_h"]
    mask = rng.random((n_steps, len(sensor_cols))) < 0.003
    df[sensor_cols] = df[sensor_cols].mask(mask)
    gap_start = int(rng.integers(0, n_steps - 1))
    gap_len = int(rng.integers(120, 360) / dt_min)
    df.loc[gap_start:gap_start + gap_len, sensor_cols] = np.nan

    labels = pd.DataFrame({
        "unit_id": unit_id,
        "gt_fault": np.where(sev > 0, fault, "healthy"),
        "gt_severity": sev.round(3),
    })
    return df, labels


# ---------------------------------------------------------------- fleet

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--units", type=int, default=20)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--freq", type=int, default=5, help="sample interval in minutes")
    ap.add_argument("--healthy-share", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    n_steps = args.days * 24 * 60 // args.freq
    t0 = pd.Timestamp("2026-01-01")
    times = pd.date_range(t0, periods=n_steps, freq=f"{args.freq}min")
    steps_per_day = 24 * 60 // args.freq

    # fault plan: a share of healthy units, the rest cycle through the fault types
    n_healthy = int(round(args.units * args.healthy_share))
    plan = ["healthy"] * n_healthy + [FAULTS[i % len(FAULTS)] for i in range(args.units - n_healthy)]
    rng.shuffle(plan)

    # how long each fault takes to develop fully (days)
    ramp_days = {"catalyst_ageing": (8, 14), "dosing_blockage": (2, 5),
                 "nox_sensor_drift": (4, 8), "temp_sensor_stuck": (0, 0)}

    sensors, labels, log = [], [], []
    for u, fault in enumerate(plan, start=1):
        unit_id = f"U{u:02d}"
        start = int(rng.integers(int(0.25 * n_steps), int(0.6 * n_steps)))
        lo, hi = ramp_days.get(fault, (0, 0))
        ramp = int(rng.uniform(lo, hi) * steps_per_day) if hi else 1
        s, l = simulate_unit(unit_id, n_steps, args.freq, rng, fault, start, ramp)
        s.insert(0, "timestamp", times)
        l.insert(0, "timestamp", times)
        sensors.append(s)
        labels.append(l)
        log.append({"unit_id": unit_id, "fault_type": fault,
                    "fault_start": times[start] if fault != "healthy" else pd.NaT,
                    "fully_developed": times[min(start + ramp, n_steps - 1)] if fault != "healthy" else pd.NaT})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(sensors).to_csv(out / "sensors.csv", index=False)
    pd.concat(labels).to_csv(out / "labels.csv", index=False)
    pd.DataFrame(log).to_csv(out / "fault_log.csv", index=False)
    print(f"Wrote {args.units} units x {n_steps} samples = {args.units * n_steps:,} rows to {out}/")
    print(pd.DataFrame(log).to_string(index=False))


if __name__ == "__main__":
    main()
