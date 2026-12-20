#!/usr/bin/env python3
"""Generate a reproducible simulated 30-min soil-moisture + ambient dataset.

Why simulated?
--------------
The assignment explicitly allows public or simulated data when data collection
is not possible.  No soil-moisture sensor hardware was detected on the
Raspberry Pi (no /dev/i2c-1, no /dev/spidev*, no USB sensor), and the Pi had no
internet access for installing extra packages.  Therefore this script creates
a realistic, fully reproducible simulated recording so that every downstream
step (preprocessing, statistics, linear regression, LSTM, plots) can be
executed and assessed on the actual device.

Scenario modelled
-----------------
* A potted plant is watered at the start (t=0) and not watered for 7 days.
* Soil moisture dries approximately exponentially (time constant 3.1 days)
  from ~74 % down to ~21 %, with a small daily evaporation cycle (peaks in
  the early afternoon) and short-term AR(1) noise.
* Air temperature (daily cycle + gentle warming trend + noise) and relative
  humidity (inverse daily cycle + noise) are recorded alongside.
* Three sensor glitches (two implausibly high, one implausibly low moisture
  readings) and five missing 30-min samples are injected to exercise data
  cleaning.  The raw 16-bit ADC reading is also recorded (simulated ADS1115,
  inverse relation to moisture).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "raw" / "soil_moisture_simulated.csv"


def generate(
    days: float = 7.0,
    interval_min: int = 30,
    start: str = "2026-12-20T16:00:00",
    seed: int = 20261220,
):
    """Return (times, soils_observed, raw_adc, temp, rh, meta)."""
    rng = np.random.default_rng(seed)
    n = int(round(days * 24 * 60 / interval_min)) + 1
    start_dt = datetime.fromisoformat(start)
    times = [start_dt + timedelta(minutes=interval_min * i) for i in range(n)]
    t_days = np.arange(n) * interval_min / 1440.0
    hours = np.array([dt.hour + dt.minute / 60.0 for dt in times])

    # ---------- soil moisture ----------
    m0, m_res, tau = 74.5, 13.0, 3.1
    base = m_res + (m0 - m_res) * np.exp(-t_days / tau)
    diurnal = -0.8 * np.sin(2.0 * math.pi * (hours - 14.0) / 24.0)
    ar = np.zeros(n)
    eps = rng.normal(0.0, 0.36, n)
    for i in range(1, n):
        ar[i] = 0.82 * ar[i - 1] + eps[i]
    soil_true = base + diurnal + ar

    # ---------- ambient sensors ----------
    temp = (
        19.2
        + 4.6 * np.sin(2.0 * math.pi * (hours - 14.5) / 24.0)
        + 0.9 * np.sin(2.0 * math.pi * t_days / 7.0 - 1.2)
        + 0.45 * t_days / 7.0
        + rng.normal(0.0, 0.22, n)
    )
    rh = (
        62.0
        - 12.0 * np.sin(2.0 * math.pi * (hours - 14.5) / 24.0)
        + 0.7 * np.sin(2.0 * math.pi * t_days / 7.0 + 0.5)
        + rng.normal(0.0, 0.9, n)
    )
    rh = np.clip(rh, 20.0, 96.0)

    # ---------- sensor glitches and missing samples ----------
    spike_up = [31, 148]
    spike_down = [89, 223]
    missing = [44, 112, 207, 266, 300]
    soil_obs = soil_true.copy()
    for i in spike_up:
        soil_obs[i] = 98.6 + (0.4 if i == 148 else 0.0)
    for i in spike_down:
        soil_obs[i] = 1.8 if i == 89 else 1.1

    temp_obs = temp.copy()
    rh_obs = rh.copy()
    for i in [44, 207]:
        temp_obs[i] = np.nan
        rh_obs[i] = np.nan

    # 16-bit ADC-style count: drier soil -> higher resistance -> higher count.
    # (Simulated inverse calibration; irrelevant to the cleaning/model code,
    # kept so the field schema matches a real ADS1115 hook-up.)
    adc = np.clip(np.rint(26200.0 - 156.0 * soil_obs), 0, 32767).astype(int)
    for i in missing:
        adc[i] = -1  # placeholder; written as blank below

    soil_out = soil_obs.copy()
    for i in missing:
        soil_out[i] = np.nan

    meta = {
        "simulated": True,
        "seed": seed,
        "start": start_dt.isoformat(),
        "interval_min": interval_min,
        "days": days,
        "rows": n,
        "model": {
            "m0": m0, "m_residual": m_res, "tau_days": tau,
            "diurnal_amp": 0.8, "ar1_rho": 0.82, "ar1_sigma": 0.36,
        },
        "spike_up_indices": spike_up,
        "spike_down_indices": spike_down,
        "missing_indices": missing,
        "note": "Simulated data; the assignment permits simulated sensor data.",
    }
    return times, soil_out, adc, temp_obs, rh_obs, meta


def write_dataset(path: Path, times, soil, adc, temp, rh, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp", "soil_moisture_pct", "soil_raw_adc",
                    "air_temperature_c", "air_humidity_pct", "source"])
        for i, dt in enumerate(times):
            def fmt(v, nd=2):
                return "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"
            adc_txt = "" if adc[i] < 0 else str(int(adc[i]))
            w.writerow([
                dt.strftime("%Y-%m-%d %H:%M:%S"),
                fmt(float(soil[i]) if not math.isnan(soil[i]) else float("nan")),
                adc_txt,
                fmt(float(temp[i]) if not math.isnan(temp[i]) else float("nan")),
                fmt(float(rh[i]) if not math.isnan(rh[i]) else float("nan")),
                "simulated",
            ])
    meta_path = path.parent / "simulation_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)


def main():
    ap = argparse.ArgumentParser(description="Generate simulated soil-moisture data")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--days", type=float, default=7.0)
    ap.add_argument("--interval-min", type=int, default=30)
    ap.add_argument("--start", default="2026-12-20T16:00:00")
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args()

    times, soil, adc, temp, rh, meta = generate(
        args.days, args.interval_min, args.start, args.seed)
    out = Path(args.out)
    write_dataset(out, times, soil, adc, temp, rh, meta)
    valid = soil[np.isfinite(soil)]
    print(f"Wrote {out} ({len(times)} rows, {args.interval_min}-min interval, "
          f"{args.days:g} days)")
    print(f"simulated moisture range: {np.nanmin(soil):.1f} .. {np.nanmax(soil):.1f} %"
          f" (observed with spikes; valid={valid.size})")
    print(f"missing={meta['missing_indices']}  up-spikes={meta['spike_up_indices']}  "
          f"down-spikes={meta['spike_down_indices']}")
    print(f"temperature range: {np.nanmin(temp):.1f} .. {np.nanmax(temp):.1f} C; "
          f"RH range: {np.nanmin(rh):.1f} .. {np.nanmax(rh):.1f} %")


if __name__ == "__main__":
    main()
