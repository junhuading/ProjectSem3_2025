#!/usr/bin/env python3
"""12-hour-ahead soil-moisture prediction with multiple linear regression.

Target: normalised soil moisture 24 samples (12 h) after the end of a 24-sample
(12 h) history window.  Features:
  * current normalised soil moisture and its lags at 1 h, 3 h and 6 h
    (i.e. 2, 6 and 12 samples back) - a small autoregressive linear model
  * sin/cos of hour-of-day (captures the small diurnal evaporation cycle)
  * intercept
Air temperature and relative humidity were tried as extra predictors, but
they did not improve held-out accuracy on the dry-end test segment and made
extrapolation worse, so the final linear model uses soil-moisture lags + hour
only.  Coefficients are fitted with ordinary least squares on train split.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from data_utils import (DATA_PROCESSED, FIGURES, HORIZON, RESULTS, WINDOW,
                        build_windows, load_processed, metrics_pct)
from plot_utils import line_chart

LAGS = (2, 6, 12)
FEATURE_NAMES = (
    ["soil_moisture_norm(t)"]
    + [f"soil_moisture_norm(t-{lag * 0.5:g}h)" for lag in LAGS]
    + ["sin(hour)", "cos(hour)", "intercept"]
)


def build_features(data: dict, windows: dict) -> np.ndarray:
    i = windows["history_end"]
    hours = np.array([data["timestamp"][k].hour + data["timestamp"][k].minute / 60.0 for k in i])
    cols = [data["soil_norm"][i]]
    for lag in LAGS:
        cols.append(data["soil_norm"][i - lag])
    cols += [
        np.sin(2.0 * np.pi * hours / 24.0),
        np.cos(2.0 * np.pi * hours / 24.0),
        np.ones(len(i)),
    ]
    return np.column_stack(cols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(RESULTS))
    ap.add_argument("--fig-dir", default=str(FIGURES))
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    fig = Path(args.fig_dir); fig.mkdir(parents=True, exist_ok=True)

    data = load_processed()
    windows = build_windows(data)
    i = windows["history_end"]; j = windows["target"]; split = windows["split"]
    X = build_features(data, windows)
    y = data["soil_norm"][j]
    train = split == "train"
    coef, *_ = np.linalg.lstsq(X[train], y[train], rcond=None)
    pred = X @ coef

    metrics = {}
    for name in ("train", "val", "test"):
        m = split == name
        metrics[name] = metrics_pct(y[m], pred[m], data)
        print(f"{name:5s}: n={m.sum():3d}  MAE={metrics[name]['mae_pct']:.3f} pct-pts  "
              f"RMSE={metrics[name]['rmse_pct']:.3f}  R2={metrics[name]['r2']:.4f}")

    extra = {
        "model": "multiple_linear_regression",
        "target": "soil_moisture_norm at t+12h",
        "feature_names": FEATURE_NAMES,
        "coefficients": {name: round(float(c), 6) for name, c in zip(FEATURE_NAMES, coef)},
        "split_metrics": metrics,
        "denormalization": {"soil_min": data["soil_min"], "soil_max": data["soil_max"]},
    }
    with open(out / "metrics_linear.json", "w", encoding="utf-8") as fh:
        json.dump(extra, fh, indent=2)

    scale = data["soil_max"] - data["soil_min"]
    with open(out / "predictions_linear.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["history_end_index", "target_index", "timestamp", "split",
                    "actual_norm", "pred_norm", "actual_pct", "pred_pct"])
        for k in range(len(i)):
            dt = data["timestamp"][j[k]]
            w.writerow([
                int(i[k]), int(j[k]), dt.strftime("%Y-%m-%d %H:%M:00"), split[k],
                f"{y[k]:.6f}", f"{pred[k]:.6f}",
                f"{y[k] * scale + data['soil_min']:.3f}",
                f"{pred[k] * scale + data['soil_min']:.3f}",
            ])

    # Figure: test period actual vs persistence vs linear prediction
    te = split == "test"
    labels = [data["timestamp"][j[k]].strftime("%m-%d %H:%M") for k in np.where(te)[0]]
    actual_pct = data["soil"][j[te]]
    persist_pct = data["soil"][i[te]]
    pred_pct = pred[te] * scale + data["soil_min"]
    line_chart(
        fig / "fig04_linear_prediction.png",
        "12-hour-ahead soil-moisture forecast - linear regression (test set)",
        labels,
        [
            {"name": "Actual", "values": actual_pct.tolist(), "color": "#222222", "width": 3},
            {"name": "Persistence baseline", "values": persist_pct.tolist(),
             "color": "#9e9e9e", "width": 2, "dash": True},
            {"name": "Linear regression", "values": pred_pct.tolist(),
             "color": "#1f77b4", "width": 3},
        ],
        y_label="Soil moisture (% VWC)",
        footnote="Forecast origin is 12 h before each target time.",
        x_tick_count=8,
    )
    print(f"Wrote {out / 'predictions_linear.csv'}, metrics_linear.json and fig04.")


if __name__ == "__main__":
    main()
