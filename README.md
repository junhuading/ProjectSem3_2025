# Project Semester 3 — Soil Moisture Trend Modelling and Prediction

Raspberry Pi 5 · Python 3.13.5 · NumPy + Pillow for the modelling pipeline ·
`gpiozero` for the real FC-28 sensor (optional `smbus2` for an ADS1115 ADC)

This folder is the Raspberry Pi side of the Project Semester 3 assignment:
a complete, reproducible pipeline for **soil-moisture data cleaning,
exploratory analysis, 12-hour-ahead forecasting with linear regression and a
lightweight LSTM, evaluation and figures**, plus the working **FC-28
soil-moisture sensor prototype** that was wired to the Raspberry Pi 5 on
2026-12-22.

> **Hardware and data note (important).** A real FC-28 probe + LM393 comparator
> module is attached to the Raspberry Pi 5 in **digital threshold mode** and is
> read on GPIO17; it reports **WET or DRY**, not a calibrated moisture
> percentage. The AO (analog) pin is not connected; I²C was disabled
> (`/dev/i2c-1` absent) and no ADS1115 ADC was available, so a continuous
> moisture percentage could not be measured. The seven-day, 30-minute
> numerical record used for preprocessing, EDA, linear regression and the LSTM
> **is therefore still a reproducible simulated dataset**, as explicitly
> permitted by the brief when data collection is challenging. All accuracy
> figures below refer to that simulated record; the real dry/wet readings in
> section 2 validate the digital hardware path only and are not used to train
> the models.

## 1. Quick start on the Raspberry Pi (modelling pipeline)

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

`run_all.sh` does **not** read the physical sensor; the sensor reader is a
standalone tool (section 2). Requirements: Python ≥ 3.10, `numpy` and `Pillow`
(the Pi already had NumPy 2.2.4 and Pillow 11.1.0; standard library otherwise).
See `requirements.txt`.

> **Pi execution record:** the full modelling pipeline was executed on the
> Raspberry Pi on 2026-12-20 (exit status 0), then again on 2026-12-22 after
> cloning the GitHub repository. See `docs/PI_EXECUTION.md` and the verbatim
> stdout in `docs/pi_run_log.txt`.

## 2. Real FC-28 soil-moisture sensor (digital threshold mode)

`src/soil_sensor.py` is the reader for the real sensor. In the as-built
configuration it reads the **digital threshold output (DO)** of the FC-28's
LM393 comparator module on **GPIO17 (BCM17, physical pin 11)**.

### 2.1 As-built wiring (tested on 2026-12-22)

| Signal | FC-28 module | Raspberry Pi 5 | Wire in the prototype |
|---|---|---|---|
| Power | VCC | 3.3 V — physical pin 1 | gray |
| Ground | GND | GND — physical pin 6 | blue |
| Digital out | DO | GPIO17 / BCM17 — physical pin 11 | purple |
| Analog out | AO | not connected | green (unused) |

The module's 4-pin header is labelled **AO, DO, GND, VCC** on the PCB. Only
three wires are needed for the digital measurement. A common ground is
required and every logic signal stays within the Pi's 3.3 V range. The
GPIO17 reading uses the Pi's **internal pull-up with active-low logic**:

```python
level = 1 - int(device.value)   # 1 = pulled high = DRY, 0 = pulled low = WET
```

The blue trimmer on the comparator module sets the wet/dry threshold; the
green LED is lit when the module is powered. The LED and DO show the
comparator state — they are **not** a calibrated moisture percentage.

![As-built FC-28 digital wiring to the Raspberry Pi 5](docs/sensor/wiring_diagram.png)

### 2.2 Reading the sensor

```bash
cd ~/projects/ProjectSem3_2025
python3 src/soil_sensor.py --mode digital --pin 17
```

Example output from the real hardware:

```text
2026-12-22T21:14:15  GPIO17  level=1  state=DRY  (digital threshold only, not a percentage)
2026-12-22T20:48:45  GPIO17  level=0  state=WET  (digital threshold only, not a percentage)
2026-12-22T20:53:33  GPIO17  level=0  state=WET  (digital threshold only, not a percentage)
```

By default one reading is printed. Useful options: `--pin` (default 17),
`--count N`, `--interval SEC`, `--csv FILE` (append rows: timestamp, mode,
gpio, level, voltage_v, moisture_pct, state), `--wet-level low|high`
(default `low`). `python3 src/soil_sensor.py --help` lists all options.

### 2.3 Dry-air and wet-tissue tests (22 December 2026)

- **Dry-air test** (probe in air, 21:14:15): `GPIO17  level=1  state=DRY`.
- **Wet-tissue test** (probe tips wrapped in wet tissue): `GPIO17  level=0
  state=WET` at 20:48:45 and again at 20:53:33.
- The green LED stayed lit in both states; only the comparator output and the
  printed state changed.
- **First hook-up bug and fix:** the first attempt connected only gray VCC and
  blue GND. The purple DO line was left floating on a loose jumper, and the
  firmware falsely reported WET. A pull-up/pull-down test with `pinctrl` and
  `gpiolib` showed GPIO17 following the internal pull-up when unconnected;
  after seating the purple DO jumper on physical pin 11, the readings became
  stable: dry air → `level=1, DRY`; wet tissue → `level=0, WET`. This was a
  wiring bug, not a sensor failure.

| Bench prototype (GPIO header exposed) | Probe inserted in the potted plant |
|---|---|
| ![FC-28 prototype on the bench](docs/sensor/prototype_bench.jpg) | ![FC-28 probes in the potted plant](docs/sensor/plant_installation.jpg) |

| Dry-air test: GPIO17 level = 1, state = DRY | Wet-tissue test: GPIO17 level = 0, state = WET |
|---|---|
| ![Dry-air test](docs/sensor/dry_air_test.jpg) | ![Wet-tissue test](docs/sensor/wet_tissue_test.jpg) |

### 2.4 Optional analog path (implemented in code, not tested here)

`src/soil_sensor.py --mode analog` contains a driver for an **ADS1115 16-bit
ADC** on I²C (`--bus 1 --address 0x48 --channel 0`), which could read AO and
estimate a moisture percentage after calibration with `--dry-voltage` and
`--wet-voltage`. It also includes a minimal `smbus2`-based ADS1115 reader.

The required extra wiring would be: FC-28 AO → ADS1115 AIN0, ADS1115 VDD →
3.3 V, GND → GND, SDA → GPIO2 (physical pin 3), SCL → GPIO3 (physical pin 5),
ADDR → GND. I²C bus 1 was not enabled on this Pi (`/dev/i2c-1` was absent) and
no ADS1115 was available in this run, so the analog path was **not exercised**;
only the digital DO path is verified. Enabling I²C would need `sudo
raspi-config nonint do_i2c 0` (the account had no usable sudo password during
the original setup).

## 3. Folder structure

```
ProjectSem3_2025/
├── README.md
├── requirements.txt
├── run_all.sh
├── data/
│   ├── raw/soil_moisture_simulated.csv      # 337 rows, raw simulated sensor log
│   ├── raw/simulation_metadata.json        # seed, true process, glitches
│   └── processed/soil_moisture_processed.csv
├── docs/
│   ├── sensor/                              # wiring diagram + prototype/test photos
│   ├── screenshots/                         # screenshot checklist workspace
│   ├── PI_EXECUTION.md                      # Raspberry Pi execution record
│   ├── pi_run_log.txt                       # verbatim pipeline stdout
│   └── REPORT_ASSETS_CHECKLIST.md           # evidence collected for the report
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
    ├── soil_sensor.py       # real FC-28 digital reader (GPIO17) + optional ADS1115 path
    ├── simulate_data.py     # reproducible 7-day simulated sensor log
    ├── preprocess.py        # cleaning, denoising, scaling, split, EDA
    ├── train_linear.py      # multiple linear regression (lag features)
    ├── train_lstm.py        # lightweight LSTM trainer (early stopping)
    ├── lstm_numpy.py        # LSTM forward/backward + Adam, from scratch
    ├── evaluate.py          # metrics, comparison figures, report tables
    ├── data_utils.py        # shared paths, loaders, windows, metrics
    └── plot_utils.py        # Pillow line/scatter charts
```

## 4. Dataset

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
The real FC-28 digital readings in section 2 are **separate spot checks** and
are not part of this simulated series.

## 5. Preprocessing (all steps in `src/preprocess.py`)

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

## 6. Forecasting task and models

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

## 7. Results (test set, 68 forecast windows, 12 h ahead)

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

These metrics are computed on the **simulated** seven-day record (section 4);
they are not measurements from the real FC-28 sensor.

## 8. Figures

| File | Content |
|---|---|
| `figures/fig01_soil_moisture_raw_vs_clean.png` | raw observations (gaps = missing, spikes visible) vs cleaned series |
| `figures/fig02_temperature.png` | simulated air temperature, 7 days |
| `figures/fig03_humidity.png` | simulated relative humidity, 7 days |
| `figures/fig04_linear_prediction.png` | test set: actual vs persistence vs linear regression |
| `figures/fig05_lstm_loss.png` | LSTM train / validation MSE by epoch (best epoch 89) |
| `figures/fig06_model_comparison.png` | test set: actual vs persistence vs linear vs LSTM |
| `figures/fig07_actual_vs_predicted_scatter.png` | test-set actual vs predicted, LSTM vs linear (y = x line) |

Sensor hardware diagrams and test photographs are in `docs/sensor/` (see
section 2).

## 9. Reproducibility

All randomness is seeded (`20261220`): simulation, LSTM initialisation and
mini-batch shuffling.  `run_all.sh` regenerates every modelling artefact from
scratch.  The full run takes only a few seconds on the Raspberry Pi 5 (LSTM
training is a few seconds in NumPy). The real sensor reader is independent of
`run_all.sh` and is run on demand (section 2).

## 10. Limitations and next steps

- The seven-day numerical series is **simulated**, not measured. The real
  FC-28 + LM393 prototype validates only a **digital WET/DRY** path on GPIO17.
  A continuous, calibrated soil-moisture percentage would require reading AO
  through an ADS1115 ADC on I²C bus 1 (address 0x48), enabling I²C, and
  calibrating against known water contents; none of that was available in the
  original run. After collecting such a real series with the same CSV columns,
  steps 2–5 can be run unchanged.
- The digital reading depends on the correct wiring: DO (purple) on GPIO17
  physical pin 11 and the internal pull-up enabled; a floating DO wire gives a
  false WET reading. The comparator's blue trimmer sets the wet/dry threshold;
  the LED state alone is not a moisture measurement.
- The brief requires at least two days (48 h) at 30-minute intervals; the
  simulated record spans seven days. A real deployment should collect several
  days across repeated wet–dry cycles.
- The test split is one short low-variance window; a rolling-origin evaluation
  over several weeks would give a more stable R².
- LSTM could be improved with a 24 h history window, hyper-parameter search,
  multiple seeds / ensembles, or a residual (persistence + correction) target.
- Next deliverables outside this repo: Agile workbook with recorded actual
  hours and burndown in hours; Bilibili demo video (<10 min) with its URL on
  the report cover; final PDF submission. The English report and GitHub
  repository are prepared separately.

## 11. Mapping to the assignment brief (Part 2 / Part 3)

| Requirement | Where |
|---|---|
| Data collection ≥ 2 days, 30-min interval, no watering (or simulated) | simulated 7 days, 30 min → `data/raw/`; real FC-28 digital spot checks → section 2 |
| Real sensor wiring and wet/dry detection | section 2, `src/soil_sensor.py`, `docs/sensor/` |
| Denoising (moving average / median filter) | median 3 + moving average 5 → `preprocess.py` |
| Normalisation [0, 1] | full-series min–max → processed CSV |
| Descriptive stats, time-series plots | section 5, `data_quality.json`, fig01–03 |
| Simple linear regression, 12 h forecast | `train_linear.py`, fig04 |
| Lightweight LSTM, periodic predictions | `train_lstm.py` / `lstm_numpy.py`, fig05–07 |
| Evaluation vs ground truth / visualisation | `evaluate.py`, `model_comparison.*` |
| Challenges & potential improvements | section 10 |

> Reminder from `Tech Report Structure.docx`: remove all red text, write the
> report in English only, and follow the cover page strictly.
