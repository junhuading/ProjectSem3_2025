# Project Semester 3 — Soil Moisture Trend Modelling and Prediction

Raspberry Pi 5 · Python 3.13.5 · NumPy + Pillow only (no pandas, matplotlib or
deep-learning framework required)

This folder is the Raspberry Pi side of the Project Semester 3 assignment:
a complete, reproducible pipeline for **soil-moisture data collection,
cleaning, exploratory analysis, 12-hour-ahead forecasting with linear
regression and a lightweight LSTM, evaluation and figures**.

> **Data note (important).** No soil-moisture sensor hardware was attached to
> the Raspberry Pi (no `/dev/i2c-1`, no `/dev/spidev*`, no USB sensor, I²C was
> not enabled and `sudo` required a password). The project brief explicitly
> allows simulated sensor data when data collection is challenging, so this
> project uses a reproducible simulated 7-day recording (see
> `src/simulate_data.py`). The CSV schema mirrors an FC-28 + ADS1115 hook-up
> so a real sensor can be dropped in later without changing the analysis
> code. **All results below are for simulated data, not measurements.**

## 1. Quick start on the Raspberry Pi

```bash
cd ~/projects/ProjectSem3_2025
bash run_all.sh
```

`run_all.sh` executes, in order:

1. `python3 src/simulate_data.py` → `data/raw/soil_moisture_simulated.csv`
2. `python3 src/preprocess.py` → processed CSV, quality report, EDA figures
3. `python3 src/train_linear.py` → linear-regression predictions and fig04
4. `python3 src/train_lstm.py` → NumPy LSTM training, weights, predictions
5. `python3 src/evaluate.py` → comparison metrics and fig05–fig07

Requirements: Python ≥ 3.10, `numpy` and `Pillow` (the Pi already had
NumPy 2.2.4 and Pillow 11.1.0; standard library otherwise). See
`requirements.txt`.

> **Pi execution record:** the full pipeline was executed on the Raspberry Pi
> on 2026-12-20 (exit status 0). See `docs/PI_EXECUTION.md` and the verbatim
> stdout in `docs/pi_run_log.txt`.

## 2. Folder structure

```
ProjectSem3_2025/
├── README.md
├── requirements.txt
├── run_all.sh
├── data/
│   ├── raw/soil_moisture_simulated.csv      # 337 rows, raw simulated sensor log
│   ├── raw/simulation_metadata.json        # seed, true process, glitches
│   └── processed/soil_moisture_processed.csv
├── figures/                                # fig01..fig07 (PNG, 1400×780)
├── models/lstm_weights.npz                 # 4 385 parameters (float64)
├── results/
│   ├── data_quality.json                   # missingness, outliers, stats, split
│   ├── predictions_linear.csv
│   ├── predictions_lstm.csv
│   ├── lstm_history.csv                    # train/val loss per epoch
│   ├── metrics_linear.json / metrics_lstm.json
│   ├── metrics.json                        # consolidated metrics + metadata
│   ├── model_comparison.csv / model_comparison.md
└── src/
    ├── simulate_data.py     # reproducible 7-day simulated sensor log
    ├── preprocess.py        # cleaning, denoising, scaling, split, EDA
    ├── train_linear.py      # multiple linear regression (lag features)
    ├── train_lstm.py        # lightweight LSTM trainer (early stopping)
    ├── lstm_numpy.py        # LSTM forward/backward + Adam, from scratch
    ├── evaluate.py          # metrics, comparison figures, report tables
    ├── data_utils.py        # shared paths, loaders, windows, metrics
    └── plot_utils.py        # Pillow line/scatter charts
```

## 3. Dataset

| Field | Description |
|---|---|
| `timestamp` | local time (UTC+08:00), 30-minute resolution, 2026-12-20 16:00 → 2026-12-27 16:00 |
| `soil_moisture_pct` | FC-28-style volumetric soil-moisture percentage (0–100) |
| `soil_raw_adc` | simulated 16-bit ADS1115 count (inverse relation to moisture) |
| `air_temperature_c` | ambient temperature (°C) |
| `air_humidity_pct` | relative humidity (%) |
| `source` | `simulated` for every row |

Simulation assumptions: pot watered at t = 0, then no water for 7 days;
exponential drying (74.5 → ~13 % residual, τ = 3.1 days) plus a small daily
evaporation cycle and AR(1) noise; daily temperature cycle + gentle warming;
inverse humidity cycle. To exercise cleaning, the log contains:
5 missing soil samples (indices 44, 112, 207, 266, 300), 2 missing
temperature/RH samples, and 4 sensor spikes (indices 31, 89, 148, 223;
values 98.6, 1.8, 99.0, 1.1 %). Metadata: `data/raw/simulation_metadata.json`.

## 4. Preprocessing (all steps in `src/preprocess.py`)

1. Sort by timestamp; 0 duplicates.
2. Missing values: 5 soil / 2 temperature / 2 RH → linear interpolation.
3. Spike detection on soil moisture: rolling median (window 5) residual;
   threshold `max(4.0, 4 × 1.4826 × MAD)` → **4 outliers** removed at
   2026-12-21 07:30, 2026-12-22 12:30, 2026-12-23 18:00, 2026-12-25 07:30;
   flagged in `soil_moisture_outlier_flag` and interpolated.
4. Denoising: **3-point median filter → 5-point moving average** on soil
   moisture only (temperature and RH are interpolated, not smoothed).
5. Chronological split **60 / 20 / 20** (no shuffle, no future leakage in
   training): train 202 samples, validation 67, test 68. Forecast targets:
   155 train / 67 val / 68 test windows.
6. Min–max normalisation of each signal to exactly [0, 1] across the
   recording. Ranges: soil 19.02–73.56 %, temperature 13.81–24.84 °C,
   RH 48.66–75.62 %. Metrics are converted back to soil-moisture percentage
   points for reporting.

Descriptive statistics (cleaned soil moisture, n = 337):

| Signal | mean | std | min | Q1 | median | Q3 | max |
|---|---:|---:|---:|---:|---:|---:|---:|
| Soil moisture (% VWC) | 37.29 | 15.22 | 19.02 | 23.88 | 32.82 | 48.22 | 73.56 |
| Air temperature (°C) | 19.42 | 3.29 | 13.81 | 16.22 | 19.43 | 22.51 | 24.84 |
| Relative humidity (%) | 61.99 | 8.56 | 48.66 | 53.41 | 61.88 | 70.78 | 75.62 |

## 5. Forecasting task and models

For every forecast origin `t`: input = the 12 h history (24 samples of
normalised soil moisture); target = soil moisture **24 samples (12 h) later**.
Total 290 forecast windows; split assigned by target time
(155 train / 67 val / 68 test).

- **Persistence baseline**: ŷ(t+12 h) = y(t).
- **Multiple linear regression** (OLS, trained on train only):
  features = current moisture + lags at 1 h, 3 h and 6 h + `sin(hour)`,
  `cos(hour)` + intercept (7 coefficients). Ambient temperature/RH were
  tested as extra predictors but did not improve held-out accuracy, so they
  were left out of the final linear model.
  Fitted equation (normalised):
  `ŷ = 0.2559·y_t + 0.0535·y_{t-1h} + 0.1821·y_{t-3h} + 0.3269·y_{t-6h}
  − 0.0054·sin(hour) + 0.0175·cos(hour) − 0.0226`
- **Lightweight LSTM** (from scratch, NumPy only, `src/lstm_numpy.py`):
  input 24 × 1 (normalised soil moisture), one LSTM layer with 32 hidden
  units, linear output, MSE loss, BPTT, Adam (lr = 0.01, batch 32), gradient
  norm clipping 5.0, forget-gate bias = 1.0. 4 385 parameters.
  Early stopping on validation MSE (patience 60): best epoch **89**,
  stopped at epoch 149; best weights restored.

## 6. Results (test set, 68 forecast windows, 12 h ahead)

| Model | MAE (pct-pts) | RMSE (pct-pts) | R² |
|---|---:|---:|---:|
| Persistence | 1.314 | 1.507 | −1.019 |
| Linear regression (lag features) | **0.489** | **0.587** | **0.694** |
| LSTM (NumPy) | 0.610 | 0.731 | 0.525 |

Validation set: linear 0.427 MAE / 0.478 RMSE / 0.914 R²; LSTM 0.544 / 0.614 /
0.859; persistence 2.253 / 2.510 / −1.362.

Key findings:

- Both learned models beat persistence; the **linear lag model is best**
  (MAE 0.489 pct-pts, 63 % lower than persistence, 20 % lower than LSTM).
- The test window (2026-12-26 06:30 → 2026-12-27 16:00) is the dry end of the
  recording; soil moisture varies little there (std 1.06 pct-pts), so R² is
  harsh/noisy (even persistence is strongly negative).  MAE/RMSE in
  percentage points are the primary comparison.
- The LSTM was run with a fixed seed and early stopping; repeated runs
  showed that validation-based early stopping is sensitive to initialization
  on this small dataset (155 training windows).  A simpler, well-regularised
  linear model with lagged features is more reliable here.
- The first training period covers the large 74 → 25 % drop while the test
  window is near the flat dry end; this distribution shift is the main
  challenge (see the linear model's residual bias in fig06/fig07).

## 7. Figures

| File | Content |
|---|---|
| `figures/fig01_soil_moisture_raw_vs_clean.png` | raw observations (gaps = missing, spikes visible) vs cleaned series |
| `figures/fig02_temperature.png` | simulated air temperature, 7 days |
| `figures/fig03_humidity.png` | simulated relative humidity, 7 days |
| `figures/fig04_linear_prediction.png` | test set: actual vs persistence vs linear regression |
| `figures/fig05_lstm_loss.png` | LSTM train / validation MSE by epoch (best epoch 89) |
| `figures/fig06_model_comparison.png` | test set: actual vs persistence vs linear vs LSTM |
| `figures/fig07_actual_vs_predicted_scatter.png` | test-set actual vs predicted, LSTM vs linear (y = x line) |

## 8. Reproducibility

All randomness is seeded (`20261220`): simulation, LSTM initialisation and
mini-batch shuffling.  `run_all.sh` regenerates every artefact from scratch.
The full run takes only a few seconds on the Raspberry Pi 5 (LSTM training is
a few seconds in NumPy).

## 9. Limitations and next steps

- Data are **simulated**, not measured (no sensor hardware / I²C / sudo).
  With an FC-28 + ADS1115 on I²C bus 1 (0x48), collect real readings with the
  same CSV columns, then run steps 2–5 unchanged.
- Three days (48 h) is the minimum recording suggested by the brief; a real
  deployment should collect at least 2 days (7 days used in simulation).
- The test split is one short low-variance window; a rolling-origin evaluation
  over several weeks would give a more stable R².
- LSTM could be improved with a 24 h history window, hyper-parameter search,
  multiple seeds / ensembles, or a residual (persistence + correction) target.
- Next deliverables (outside this repo): Agile Excel (Product Backlog, Sprint
  Plan, burndown in Hours), English report with cover page and appendices,
  GitHub repository with commit history, <10 min video.

## 10. Mapping to the assignment brief (Part 2 / Part 3)

| Requirement | Where |
|---|---|
| Data collection ≥ 2 days, 30-min interval, no watering (or simulated) | simulated 7 days, 30 min → `data/raw/` |
| Denoising (moving average / median filter) | median 3 + moving average 5 → `preprocess.py` |
| Normalisation [0, 1] | full-series min–max → processed CSV |
| Descriptive stats, time-series plots | section 4, `data_quality.json`, fig01–03 |
| Simple linear regression, 12 h forecast | `train_linear.py`, fig04 |
| Lightweight LSTM, periodic predictions | `train_lstm.py` / `lstm_numpy.py`, fig05–07 |
| Evaluation vs ground truth / visualisation | `evaluate.py`, `model_comparison.*` |
| Challenges & potential improvements | section 9 |

> Reminder from `Tech Report Structure.docx`: remove all red text, write the
> report in English only, and follow the cover page strictly.
