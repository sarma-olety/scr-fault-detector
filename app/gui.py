"""
gui.py - SCR Fault Detector desktop tool (Windows, also runs on macOS/Linux).

  python app/gui.py

Pick a folder that contains sensors.csv, click Analyse, select an engine to see
its plots, and export an Excel report. Build a single Windows .exe with
build_exe.bat (PyInstaller); the trained models in models/ are bundled into it.
"""

import os
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk


def base_dir():
    """Project root when run from source; the unpacked bundle when run as a PyInstaller .exe."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[1]


BASE = base_dir()
sys.path.insert(0, str(BASE / "src"))

import pandas as pd  # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import pipeline  # noqa: E402
import report  # noqa: E402

MODEL_DIR = BASE / "models"
COLUMNS = [("unit_id", "Engine", 70), ("status", "Status", 70), ("alarm_time", "First alarm", 130),
           ("alarm_source", "Source", 70), ("diagnosis", "Diagnosis", 190),
           ("confidence", "Confidence", 80), ("efficiency_last_24h", "Efficiency (24 h)", 110)]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SCR Fault Detector")
        self.geometry("1280x760")
        self.minsize(1000, 600)
        self.result = None
        self.folder = tk.StringVar(value=str(BASE / "data" / "test_raw"))
        self.status = tk.StringVar(value="Choose a folder with sensors.csv and click Analyse.")
        self._build()

    # ------------------------------------------------------------ layout
    def _build(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Data folder:").pack(side="left")
        ttk.Entry(top, textvariable=self.folder, width=70).pack(side="left", padx=6, fill="x", expand=True)
        ttk.Button(top, text="Browse…", command=self.browse).pack(side="left")
        self.analyse_btn = ttk.Button(top, text="Analyse", command=self.analyse)
        self.analyse_btn.pack(side="left", padx=6)

        # pack the bottom bar before the expanding body so it is never squeezed off-screen
        bottom = ttk.Frame(self, padding=8)
        bottom.pack(side="bottom", fill="x")
        self.export_btn = ttk.Button(bottom, text="Export Excel report", command=self.export, state="disabled")
        self.export_btn.pack(side="left")
        self.save_btn = ttk.Button(bottom, text="Save plot", command=self.save_plot, state="disabled")
        self.save_btn.pack(side="left", padx=6)
        ttk.Label(bottom, textvariable=self.status).pack(side="left", padx=12)

        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=8)

        left = ttk.Frame(body)
        self.tree = ttk.Treeview(left, columns=[c[0] for c in COLUMNS], show="headings", selectmode="browse")
        for key, title, width in COLUMNS:
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, anchor="w")
        self.tree.tag_configure("alarm", background="#fde2e2")
        self.tree.bind("<<TreeviewSelect>>", self.on_select)
        sb = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        body.add(left, weight=1)

        right = ttk.Frame(body)
        self.fig = Figure(figsize=(7, 5.5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        body.add(right, weight=2)

    # ------------------------------------------------------------ actions
    def browse(self):
        d = filedialog.askdirectory(initialdir=self.folder.get() or str(BASE))
        if d:
            self.folder.set(d)

    def analyse(self):
        folder = Path(self.folder.get())
        if not (folder / "sensors.csv").exists():
            messagebox.showerror("No data", f"sensors.csv not found in\n{folder}")
            return
        if not (MODEL_DIR / "scr_models.joblib").exists():
            messagebox.showerror("No models", "Trained models not found.\n"
                                 "Run:  python src/pipeline.py train")
            return
        self.analyse_btn.config(state="disabled")
        self.status.set("Analysing…")
        threading.Thread(target=self._analyse_worker, args=(folder,), daemon=True).start()

    def _analyse_worker(self, folder):
        try:
            res = pipeline.analyse(folder, MODEL_DIR, log=lambda *_: None)
            self.after(0, self._show_result, res)
        except Exception as e:  # show any failure instead of dying silently
            self.after(0, self._show_error, e)

    def _show_error(self, e):
        self.analyse_btn.config(state="normal")
        self.status.set("Analysis failed.")
        messagebox.showerror("Analysis failed", str(e))

    def _show_result(self, res):
        self.result = res
        self.tree.delete(*self.tree.get_children())
        for _, r in res["summary"].iterrows():
            alarm = r["status"] == "ALARM"
            diag = r.get("diag_rule_confirmed") if isinstance(r.get("diag_rule_confirmed"), str) \
                else r.get("diag_rule_at_alarm")
            conf = r.get("confidence_confirmed") if isinstance(r.get("diag_rule_confirmed"), str) \
                else r.get("confidence_at_alarm")
            values = [r["unit_id"], r["status"],
                      f"{pd.Timestamp(r['alarm_time']):%Y-%m-%d %H:%M}" if alarm else "",
                      r["alarm_source"] if alarm else "",
                      report.pretty(diag) if alarm else "",
                      f"{conf:.2f}" if alarm and pd.notna(conf) else "",
                      "" if pd.isna(r["efficiency_last_24h"]) else f"{r['efficiency_last_24h']:.2f}"]
            self.tree.insert("", "end", iid=r["unit_id"], values=values, tags=("alarm",) if alarm else ())
        n = int((res["summary"]["status"] == "ALARM").sum())
        self.status.set(f"{n} of {len(res['summary'])} engines in alarm. Select an engine to see its plots.")
        self.analyse_btn.config(state="normal")
        self.export_btn.config(state="normal")
        self.save_btn.config(state="normal")
        first = next((i for i in self.tree.get_children() if "alarm" in self.tree.item(i, "tags")),
                     next(iter(self.tree.get_children()), None))
        if first:
            self.tree.selection_set(first)

    def on_select(self, _event=None):
        if not self.result or not self.tree.selection():
            return
        unit = self.tree.selection()[0]
        row = self.result["summary"].set_index("unit_id").loc[unit].to_dict()
        report.unit_figure(self.result["hourly"], unit, row, self.result["bundle"]["h"], fig=self.fig)
        self.canvas.draw_idle()

    def export(self, path=None):
        path = path or filedialog.asksaveasfilename(defaultextension=".xlsx", initialfile="scr_report.xlsx",
                                                    filetypes=[("Excel", "*.xlsx")])
        if path:
            report.write_excel(self.result, path)
            self.status.set(f"Saved {path}")
        return path

    def save_plot(self, path=None):
        path = path or filedialog.asksaveasfilename(defaultextension=".png", initialfile="engine_plot.png",
                                                    filetypes=[("PNG image", "*.png")])
        if path:
            self.fig.savefig(path)
            self.status.set(f"Saved {path}")
        return path


def selftest(folder, out_dir):
    """Headless smoke test used to check a build: analyse, plot, export, screenshot, quit."""
    app = App()
    app.folder.set(folder)
    res = pipeline.analyse(Path(folder), MODEL_DIR, log=lambda *_: None)
    app._show_result(res)
    app.update()
    app.on_select()
    app.update()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    app.export(str(out / "selftest_report.xlsx"))
    app.save_plot(str(out / "selftest_plot.png"))
    app.update()
    try:
        from PIL import ImageGrab
        x, y = app.winfo_rootx(), app.winfo_rooty()
        ImageGrab.grab(bbox=(x, y, x + app.winfo_width(), y + app.winfo_height()),
                       xdisplay=os.environ.get("DISPLAY")).save(out / "selftest_window.png")
    except Exception as e:  # screenshots are optional
        print("screenshot skipped:", e)
    print(app.status.get())
    app.destroy()


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--selftest":
        selftest(sys.argv[2], sys.argv[3])
    else:
        App().mainloop()
