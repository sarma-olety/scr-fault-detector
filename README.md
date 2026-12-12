# SCR Fault Detector

Condition monitoring and fault diagnosis for **SCR (selective catalytic reduction) exhaust after-treatment** on diesel engines.
It reads time-stamped sensor data from a fleet of engines, raises an alarm when an engine stops behaving like a healthy one, and names the likely cause.

> **The data is simulated.** Real fleet data from SCR systems is not public, so `src/simulate.py` generates a realistic fleet with four injected failure modes. The physics is simplified (see [Limitations](#limitations)).

![Desktop tool](docs/gui_screenshot.png)

## Results on an unseen fleet

The models and limits were tuned on one simulated fleet (seed 42). They were then tested once on a second fleet (seed 99) that was never used for tuning: 20 engines, 30 days and about 12,300 running hours.

| Fault | Engines | Detected | Mean time to alarm | Range | Isolation Forest baseline |
| --- | --- | --- | --- | --- | --- |
| Catalyst ageing | 3 | 3 | 17.2 h | 15.4–18.6 h | 3 detected, mean 66.8 h |
| Dosing valve blockage | 3 | 3 | 4.6 h | 4.1–5.6 h | 3 detected, mean 20.9 h |
| NOx sensor drift | 3 | 3 | 29.2 h | 24.3–34.5 h | 1 detected, 315.5 h |
| Temperature sensor stuck | 3 | 3 | 4.6 h | 4.2–4.9 h | 2 detected, mean 42.7 h |

- **0 missed faults** and **0 false alarms** in 8,080 healthy running hours. With only 8 healthy engines, that means the false-alarm rate is low, not that it is proven to be zero.
- **Diagnosis accuracy:**
  - At the moment of the alarm: rule table 83%, random forest 75%.
  - 24 h after the alarm: both 100%.
  - Early dosing blockages and sensor drift look alike until the ammonia-slip signature develops.
- **Healthy model error:** outlet NOx is predicted within 2.0 ppm (MAE) on held-out healthy data. Typical outlet NOx is about 70 ppm.

![Detection delay](docs/detection_delay.png)
![Confusion matrices](docs/confusion_confirmed.png)

## How it works

```mermaid
flowchart LR
    A[simulate.py<br/>sensors.csv] --> B[clean.py<br/>gaps, steady warm operation]
    B --> C[model.py<br/>healthy NOx out and NH3 slip]
    C --> D[monitor.py<br/>residual z-score, CUSUM]
    B --> E[rules.py<br/>stuck sensor, impossible values]
    D --> F[diagnose.py<br/>signature: rule table + random forest]
    E --> G[alarms.csv / Excel / GUI]
    F --> G
```

1. **Clean** (`clean.py`). Fill gaps of up to 15 minutes and leave longer outages empty. Keep only running, warm (250–480 °C), steady operation, where the catalyst should work well. Resample to 15-minute means.
2. **Rules** (`rules.py`). Flag a temperature sensor whose 2-hour standard deviation falls below 0.5 °C while the load moves by more than 15%. Also flag outlet NOx above inlet NOx, and out-of-range values. A rule must hold for 1 hour before it alarms.
3. **Healthy model** (`model.py`). Two gradient-boosting regressors predict outlet NOx and ammonia slip from inlet NOx, temperature, exhaust flow, load and urea dose command. They are trained only on the first 7 days, when all engines are healthy, as during commissioning.
4. **Monitor** (`monitor.py`).
   - The residual is the measured value minus the healthy prediction, averaged per hour and scaled to a z-score.
   - A one-sided CUSUM chart (k = 0.5) adds up small, persistent shifts that a fixed threshold would miss.
   - The limit h is 1.25 × the highest CUSUM peak seen on healthy training engines.
5. **Diagnose** (`diagnose.py`). Over the 24 h before a diagnosis, the code computes a signature:
   - the mean NOx and NH3 residuals and their slopes
   - the correlation of the NOx residual with the NOx the healthy catalyst should remove
   - the mean efficiency

   The physics behind the rule table:

   | Fault | NOx out residual | NH3 slip residual |
   | --- | --- | --- |
   | Catalyst ageing | up | **up** (unused ammonia) |
   | Dosing blockage | up, fast | **down** (too little ammonia) |
   | NOx sensor drift | slightly up, constant offset | unchanged |
   | Temperature sensor stuck | caught by the rule | |

   A random forest (scikit-learn, `GroupKFold` by engine, 85% cross-validated accuracy on training windows) is compared with the rule table.
6. **Baseline** (`evaluate.py`). An Isolation Forest is trained on the same healthy period, with its limit tuned the same way (no alarms on healthy training engines). It detects later and misses 3 of 12 faults. Modelling the healthy physics first is what makes small drifts visible.

## Run it

Requires Python 3.10 or newer. Tested with Python 3.12 and 3.13, pandas 3.0, scikit-learn 1.9 and numpy 2.5.

```bash
pip install -r requirements.txt

python src/simulate.py                                   # training fleet  -> data/raw/
python src/simulate.py --seed 99 --out data/test_raw     # unseen fleet    -> data/test_raw/
python src/pipeline.py train                             # models -> models/
python src/evaluate.py                                   # metrics + figures -> reports/evaluation/
python src/pipeline.py analyse --raw data/test_raw --out reports/latest --excel
python app/gui.py                                        # desktop tool
pytest                                                   # unit tests
```

The `train` step takes about 7 s and `evaluate` about 6 s on a laptop. All steps are seeded, so a rerun gives the same numbers. Different library versions can shift them slightly.

**Windows .exe.** After training, run `build_exe.bat`. It uses PyInstaller to bundle the app and the trained models into `dist\SCRFaultDetector.exe`. Engineers can then run it without Python.

**MATLAB.** After `evaluate.py`, open `matlab/` and run `residual_monitor` to recompute every CUSUM alarm from the exported residuals and check that it matches Python. Run `plot_unit('U01')` for one engine's plots. These use `readtable` and `jsondecode` and need R2019a or newer.

## Project structure

```
src/simulate.py     fleet data generator with 4 fault types
src/clean.py        gap filling, steady-state filter, resampling
src/rules.py        stuck-sensor and plausibility rules
src/model.py        healthy-behaviour regressors
src/monitor.py      residual z-scores, CUSUM
src/diagnose.py     fault signatures, rule table, random forest
src/pipeline.py     train / analyse commands
src/evaluate.py     metrics, baseline, figures
src/report.py       plots and Excel export
app/gui.py          Tkinter desktop tool
matlab/             CUSUM re-implementation and plots
notebooks/01_eda.ipynb   data exploration and fault signatures
tests/test_rules.py      pytest unit tests
```

## Design decisions

- **Model healthy behaviour, then watch residuals.** Faults are rare and varied, so learning "normal" generalises better than trying to learn every fault. It needs no fault labels to detect, only to name the fault.
- **CUSUM over a fixed threshold.** Catalyst ageing and sensor drift start smaller than the noise. CUSUM adds up the evidence over time, so they are caught within about a day.
- **Rules where physics is enough.** A stuck sensor does not need machine learning, and a rule is easier for an engineer to trust and audit.
- **Honest evaluation.** Splits are by engine, never by row. Limits are tuned on healthy engines only, and the final numbers come from one run on a fleet that was never used for tuning.
- **Efficiency.** All rolling statistics use pandas `rolling()`, which is O(n) per signal, rather than recomputing each window, which would be O(n·w). Only the needed columns are loaded, with float32 types. Processed data is stored as Parquet.

## Limitations

- **Simplified physics.** The data is simulated: the catalyst model, the noise and the fault shapes are simplified.
- **Feed-forward dosing.** The urea dosing controller does not react to the outlet NOx sensor. With closed-loop dosing, a drifting sensor would cause real over-dosing and would look different.
- **Small test fleet.** It has 20 engines. A real fleet would also need per-engine baselines and seasonal effects such as ambient temperature and fuel quality.
- **One fault per engine, starting after day 7.** Overlapping faults, and faults present from commissioning, are not covered.

## Next steps

- Closed-loop dosing and NOx-sensor cross-checks against the controller's expected value.
- Estimating remaining time until the engine breaks an emission limit, by extrapolating the efficiency trend.
- Running on streaming data, with incremental CUSUM per engine.
