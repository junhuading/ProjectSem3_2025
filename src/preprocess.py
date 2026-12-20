#!/usr/bin/env python3
"""Preprocess the raw soil-moisture CSVs.

Steps
-----
1. Parse timestamps, sort chronologically, report duplicates.
2. Report and linearly interpolate missing values.
3. Detect sensor spikes on soil moisture with a rolling-median residual rule,
   mark them and replace them by interpolation.
4. Denoise: 3-point median filter followed by a centred 5-point moving average.
5. Chronological 60 / 20 / 20 train / validation / test split.
6. Min-max normalise each variable to exactly [0, 1] (fitted on the full
   recording, as required by the brief).
7. Descriptive statistics (JSON), processed CSV and EDA figures.

No third-party packages beyond NumPy and Pillow are required.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from data_utils import DATA_PROCESSED, DATA_RAW, FIGURES, RESULTS
from plot_utils import line_chart


# ----------------------------- numeric helpers -----------------------------
def fill_missing(x: np.ndarray) -> np.ndarray:
    """Linearly interpolate interior NaNs; carry nearest value at the ends."""
    x = np.asarray(x, dtype=float).copy()
    good = np.isfinite(x)
    if good.all():
        return x
    if not good.any():
        return np.zeros_like(x)
    idx = np.arange(len(x))
    x[~good] = np.interp(idx[~good], idx[good], x[good])
    return x


def rolling_median(x: np.ndarray, k: int) -> np.ndarray:
    half = k // 2
    out = np.empty_like(x)
    for i in range(len(x)):
        seg = x[max(0, i - half): min(len(x), i + half + 1)]
        seg = seg[np.isfinite(seg)]
        out[i] = np.median(seg) if seg.size else np.nan
    return out


def rolling_mean(x: np.ndarray, k: int) -> np.ndarray:
    half = k // 2
    out = np.empty_like(x)
    for i in range(len(x)):
        seg = x[max(0, i - half): min(len(x), i + half + 1)]
        out[i] = np.mean(seg)
    return out


def describe(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return {
        "n": int(x.size),
        "mean": round(float(np.mean(x)), 4),
        "std": round(float(np.std(x)), 4),
        "min": round(float(np.min(x)), 4),
        "q1": round(float(np.quantile(x, 0.25)), 4),
        "median": round(float(np.median(x)), 4),
        "q3": round(float(np.quantile(x, 0.75)), 4),
        "max": round(float(np.max(x)), 4),
    }


# ------------------------------- main logic --------------------------------
def main():
    ap = argparse.ArgumentParser(description="Preprocess raw sensor data")
    ap.add_argument("--input", default=str(DATA_RAW / "soil_moisture_simulated.csv"))
    ap.add_argument("--outdir", default=str(DATA_PROCESSED))
    ap.add_argument("--figdir", default=str(FIGURES))
    ap.add_argument("--resultdir", default=str(RESULTS))
    args = ap.parse_args()

    input_path = Path(args.input)
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    figdir = Path(args.figdir); figdir.mkdir(parents=True, exist_ok=True)
    resultdir = Path(args.resultdir); resultdir.mkdir(parents=True, exist_ok=True)

    with open(input_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    times = [datetime.fromisoformat(r["timestamp"]) for r in rows]
    order = np.argsort([t.timestamp() for t in times])
    rows = [rows[i] for i in order]
    times = [times[i] for i in order]

    def col(name):
        out = []
        for r in rows:
            v = r.get(name, "")
            out.append(np.nan if v in ("", None) else float(v))
        return np.asarray(out, dtype=float)

    soil_raw = col("soil_moisture_pct")
    temp_raw = col("air_temperature_c")
    rh_raw = col("air_humidity_pct")
    n = len(rows)
    duplicates = n - len({t.timestamp() for t in times})
    assert duplicates == 0, "duplicate timestamps found"

    # 1. missing values
    missing_soil = ~np.isfinite(soil_raw)
    missing_temp = ~np.isfinite(temp_raw)
    missing_rh = ~np.isfinite(rh_raw)
    soil_filled = fill_missing(soil_raw)
    temp_filled = fill_missing(temp_raw)
    rh_filled = fill_missing(rh_raw)

    # 2. outlier / spike detection on soil moisture (Hampel-style)
    med5 = rolling_median(soil_filled, 5)
    resid = soil_filled - med5
    mad = float(np.median(np.abs(resid - np.median(resid))))
    threshold = max(4.0, 4.0 * 1.4826 * mad)
    outlier_mask = np.abs(resid) > threshold
    soil_no_spike = soil_filled.copy()
    soil_no_spike[outlier_mask] = np.nan
    soil_no_spike = fill_missing(soil_no_spike)

    # 3. denoise: median filter (k=3) then moving average (k=5)
    soil_clean = rolling_mean(rolling_median(soil_no_spike, 3), 5)

    # 4. chronological split 60 / 20 / 20
    n_train = int(n * 0.60)
    n_val = int(n * 0.20)
    split = ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)
    train_mask = np.array([s == "train" for s in split])

    # 5. min-max normalisation to [0, 1] over the recorded series
    def bounds(x):
        return float(np.min(x)), float(np.max(x))

    soil_lo, soil_hi = bounds(soil_clean)
    temp_lo, temp_hi = bounds(temp_filled)
    rh_lo, rh_hi = bounds(rh_filled)

    def norm(x, lo, hi):
        return (x - lo) / (hi - lo)

    soil_norm = norm(soil_clean, soil_lo, soil_hi)
    temp_norm = norm(temp_filled, temp_lo, temp_hi)
    rh_norm = norm(rh_filled, rh_lo, rh_hi)

    # 6. write processed CSV
    outcsv = outdir / "soil_moisture_processed.csv"
    with open(outcsv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "timestamp", "split",
            "soil_moisture_pct_raw", "soil_moisture_outlier_flag",
            "soil_moisture_pct_clean", "air_temperature_c", "air_humidity_pct",
            "soil_moisture_norm", "air_temperature_norm", "air_humidity_norm",
        ])
        for i in range(n):
            w.writerow([
                times[i].strftime("%Y-%m-%d %H:%M:%S"), split[i],
                "" if not np.isfinite(soil_raw[i]) else f"{soil_raw[i]:.2f}",
                int(outlier_mask[i]),
                f"{soil_clean[i]:.2f}", f"{temp_filled[i]:.2f}", f"{rh_filled[i]:.2f}",
                f"{soil_norm[i]:.6f}", f"{temp_norm[i]:.6f}", f"{rh_norm[i]:.6f}",
            ])

    split_info = {}
    for name in ("train", "val", "test"):
        idx = [i for i, s in enumerate(split) if s == name]
        split_info[name] = {
            "n": len(idx),
            "start": times[idx[0]].strftime("%Y-%m-%d %H:%M:%S"),
            "end": times[idx[-1]].strftime("%Y-%m-%d %H:%M:%S"),
        }

    spike_idx = [int(i) for i in np.where(outlier_mask)[0]]
    quality = {
        "input": str(input_path),
        "rows": n,
        "duplicates": duplicates,
        "missing": {
            "soil_moisture_pct": int(missing_soil.sum()),
            "air_temperature_c": int(missing_temp.sum()),
            "air_humidity_pct": int(missing_rh.sum()),
        },
        "outliers": {
            "method": "rolling median (window 5) residual; threshold max(4.0, 4*1.4826*MAD)",
            "mad": round(mad, 4),
            "threshold": round(threshold, 4),
            "count": len(spike_idx),
            "indices": spike_idx,
            "timestamps": [times[i].strftime("%Y-%m-%d %H:%M:%S") for i in spike_idx],
            "values": [round(float(soil_raw[i]), 2) for i in spike_idx],
        },
        "denoising": "3-point median filter, then 5-point centred moving average (soil moisture only)",
        "normalization": {
            "soil_moisture_pct_clean": {"min": round(soil_lo, 4), "max": round(soil_hi, 4)},
            "air_temperature_c": {"min": round(temp_lo, 4), "max": round(temp_hi, 4)},
            "air_humidity_pct": {"min": round(rh_lo, 4), "max": round(rh_hi, 4)},
        },
        "statistics": {
            "soil_moisture_pct_raw_observed": describe(soil_raw[np.isfinite(soil_raw)]),
            "soil_moisture_pct_clean": describe(soil_clean),
            "air_temperature_c": describe(temp_filled),
            "air_humidity_pct": describe(rh_filled),
        },
        "splits": split_info,
    }
    with open(resultdir / "data_quality.json", "w", encoding="utf-8") as fh:
        json.dump(quality, fh, indent=2)

    # 7. EDA figures
    x_labels = [t.strftime("%m-%d %H:%M") for t in times]
    raw_plot = [None if not np.isfinite(v) else float(v) for v in soil_raw]
    clean_plot = [float(v) for v in soil_clean]
    line_chart(
        figdir / "fig01_soil_moisture_raw_vs_clean.png",
        "Soil moisture (simulated): raw observations vs cleaned series",
        x_labels,
        [
            {"name": "Raw observations", "values": raw_plot, "color": "#9e9e9e", "width": 2},
            {"name": "Cleaned (median 3 + moving average 5)", "values": clean_plot,
             "color": "#1f77b4", "width": 3},
        ],
        y_label="Soil moisture (% VWC)",
        footnote="Simulated data (sensor not attached). Gaps = missing samples; spikes = injected sensor glitches.",
        x_tick_count=8,
    )
    line_chart(
        figdir / "fig02_temperature.png",
        "Simulated air temperature over the 7-day recording",
        x_labels,
        [{"name": "Air temperature", "values": [float(v) for v in temp_filled],
          "color": "#d62728", "width": 2}],
        y_label="Temperature (deg C)",
        footnote="Simulated data (sensor not attached).",
        x_tick_count=8,
    )
    line_chart(
        figdir / "fig03_humidity.png",
        "Simulated relative humidity over the 7-day recording",
        x_labels,
        [{"name": "Relative humidity", "values": [float(v) for v in rh_filled],
          "color": "#2ca02c", "width": 2}],
        y_label="Relative humidity (%)",
        footnote="Simulated data (sensor not attached).",
        x_tick_count=8,
    )

    print(f"Processed {n} rows -> {outcsv}")
    print(f"missing (soil/temp/RH): {int(missing_soil.sum())}/{int(missing_temp.sum())}/{int(missing_rh.sum())}")
    print(f"outliers detected: {len(spike_idx)} at {quality['outliers']['timestamps']}")
    print("normalization ranges (full series):",
          f"soil {soil_lo:.2f}..{soil_hi:.2f}",
          f"temp {temp_lo:.2f}..{temp_hi:.2f}",
          f"RH {rh_lo:.2f}..{rh_hi:.2f}")
    print("splits:", split_info)
    print("clean stats:", quality["statistics"]["soil_moisture_pct_clean"])


if __name__ == "__main__":
    main()
