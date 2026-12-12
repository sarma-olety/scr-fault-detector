"""
report.py - Plots and the Excel report, shared by the command line and the GUI.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # the GUI switches to its own Tk backend before importing this
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

LABELS = {
    "catalyst_ageing": "Catalyst ageing",
    "dosing_blockage": "Dosing blockage",
    "nox_sensor_drift": "NOx sensor drift",
    "temp_sensor_stuck": "Temperature sensor stuck",
    "nox_sensor_implausible": "NOx sensor implausible",
    "value_out_of_range": "Value out of range",
    "insufficient_data": "Insufficient data",
}


def pretty(name):
    return LABELS.get(name, name) if isinstance(name, str) else ""


def unit_figure(hourly, unit, summary_row=None, h=None, fig=None):
    """Three stacked panels for one unit: efficiency, residual z-scores, CUSUM."""
    fig = fig or Figure(figsize=(9, 6.5), dpi=100)
    fig.clear()
    ax1, ax2, ax3 = fig.subplots(3, 1, sharex=True)
    g = hourly[hourly["unit_id"] == unit].sort_values("timestamp")

    ax1.plot(g["timestamp"], g["efficiency"], lw=1, color="#2b6cb0")
    ax1.set_ylabel("NOx conversion")
    ax1.set_ylim(0, 1)
    ax2.plot(g["timestamp"], g["nox_z"], lw=1, color="#c05621", label="NOx out residual")
    ax2.plot(g["timestamp"], g["nh3_z"], lw=1, color="#2f855a", label="NH3 slip residual")
    ax2.axhline(0, color="grey", lw=0.6)
    ax2.set_ylabel("residual (z)")
    ax2.legend(loc="upper left", fontsize=8, frameon=False)
    ax3.plot(g["timestamp"], g["cusum"], lw=1, color="#553c9a")
    if h is not None:
        ax3.axhline(h, color="#c53030", ls="--", lw=1, label=f"alarm limit h = {h}")
        ax3.legend(loc="upper left", fontsize=8, frameon=False)
    ax3.set_ylabel("CUSUM")

    title = f"Unit {unit}"
    if summary_row is not None and summary_row.get("status") == "ALARM":
        t = summary_row["alarm_time"]
        for ax in (ax1, ax2, ax3):
            ax.axvline(t, color="#c53030", lw=1)
        diag = summary_row.get("diag_rule_confirmed") or summary_row.get("diag_rule_at_alarm")
        title += f": ALARM {pd.Timestamp(t):%d %b %H:%M} ({summary_row['alarm_source']}), {pretty(diag)}"
    else:
        title += ": no alarm"
    ax1.set_title(title, fontsize=11, loc="left")
    for ax in (ax1, ax2, ax3):
        ax.grid(alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def save_unit_figures(result, out_dir, only_alarms=True):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s = result["summary"]
    paths = []
    for _, row in s.iterrows():
        if only_alarms and row["status"] != "ALARM":
            continue
        fig = unit_figure(result["hourly"], row["unit_id"], row, result["bundle"]["h"])
        p = out / f"unit_{row['unit_id']}.png"
        fig.savefig(p)
        plt.close("all")
        paths.append(p)
    return paths


def write_excel(result, path):
    """Summary sheet (one row per unit) + hourly residuals sheet."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    s = result["summary"].copy()
    for c in [c for c in s.columns if c.startswith("diag_")]:
        s[c] = s[c].map(pretty)
    hourly = result["hourly"][["unit_id", "timestamp", "efficiency", "nox_resid", "nh3_resid",
                                "nox_z", "nh3_z", "cusum", "alarm"]].copy()
    num = ["efficiency", "nox_resid", "nh3_resid", "nox_z", "nh3_z", "cusum"]
    hourly[num] = hourly[num].round(3)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        s.to_excel(xw, sheet_name="Summary", index=False)
        hourly.to_excel(xw, sheet_name="Hourly residuals", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 40)
    return path
