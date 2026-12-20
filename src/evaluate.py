#!/usr/bin/env python3
"""Compare persistence, linear regression and LSTM on the 12 h forecast task.

Reads the prediction CSVs produced by train_linear.py and train_lstm.py,
adds the persistence baseline, computes MAE / RMSE / R^2 per split, writes
machine-readable metrics and the remaining evaluation figures.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from data_utils import (FIGURES, HORIZON, RESULTS, SAMPLE_MINUTES, WINDOW,
                        build_windows, load_processed, metrics_pct)
from plot_utils import line_chart, scatter_plot


def read_predictions(path: Path, windows: dict) -> np.ndarray:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    targets = np.array([int(r["target_index"]) for r in rows])
    assert np.array_equal(targets, windows["target"]), f"target mismatch in {path.name}"
    splits = [r["split"] for r in rows]
    assert splits == list(windows["split"]), f"split mismatch in {path.name}"
    return np.array([float(r["pred_norm"]) for r in rows])


def main():
    data = load_processed()
    windows = build_windows(data)
    i = windows["history_end"]; j = windows["target"]; split = windows["split"]
    y_true_norm = data["soil_norm"][j]
    y_true_pct = data["soil"][j]
    persistence_norm = data["soil_norm"][i]
    persistence_pct = data["soil"][i]

    pred_lin_norm = read_predictions(RESULTS / "predictions_linear.csv", windows)
    pred_lstm_norm = read_predictions(RESULTS / "predictions_lstm.csv", windows)
    scale = data["soil_max"] - data["soil_min"]

    models = {
        "persistence": persistence_norm,
        "linear_regression": pred_lin_norm,
        "lstm_numpy": pred_lstm_norm,
    }
    metrics = {}
    rows_out = []
    for name, pred in models.items():
        metrics[name] = {}
        for sp in ("train", "val", "test"):
            m = split == sp
            mm = metrics_pct(y_true_norm[m], pred[m], data)
            mm["mae_pct"] = round(float(mm["mae_pct"]), 4)
            mm["rmse_pct"] = round(float(mm["rmse_pct"]), 4)
            metrics[name][sp] = mm
            rows_out.append([name, sp, mm["n"], mm["mae_pct"], mm["rmse_pct"], mm["r2"]])
            if sp == "test":
                print(f"{name:18s} test: MAE={mm['mae_pct']:.3f} pct-pts  "
                      f"RMSE={mm['rmse_pct']:.3f}  R2={mm['r2']:.4f}  n={mm['n']}")

    # merge model metadata if present
    meta = {}
    for fname in ("metrics_linear.json", "metrics_lstm.json"):
        p = RESULTS / fname
        if p.exists():
            with open(p, encoding="utf-8") as fh:
                meta[fname.replace("metrics_", "").replace(".json", "")] = json.load(fh)

    out = {
        "task": "12-hour-ahead soil moisture prediction (normalised, then back-transformed to % VWC)",
        "window_steps": WINDOW,
        "window_minutes": WINDOW * SAMPLE_MINUTES,
        "horizon_steps": HORIZON,
        "horizon_minutes": HORIZON * SAMPLE_MINUTES,
        "split": {sp: int((split == sp).sum()) for sp in ("train", "val", "test")},
        "note": "R^2 is reported on a low-variance dry-end test window; MAE/RMSE in soil-moisture percentage points are the primary comparison.",
        "models": {name: {"split_metrics": metrics[name]} for name in models},
        "model_metadata": meta,
    }
    with open(RESULTS / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    with open(RESULTS / "model_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "split", "n", "mae_pct", "rmse_pct", "r2"])
        w.writerows(rows_out)

    lines = [
        "# Model comparison (12 h ahead, soil moisture)",
        "",
        "Chronological split: train / val / test = %d / %d / %d targets." % (
            out["split"]["train"], out["split"]["val"], out["split"]["test"]),
        "",
        "| Model | Split | n | MAE (pct-pts) | RMSE (pct-pts) | R^2 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in rows_out:
        lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.3f} | {r[4]:.3f} | {r[5]:.3f} |")
    te_std = float(np.std(y_true_pct[split == "test"]))
    lines += [
        "",
        "The test window covers the dry end of the recording (2026-12-26 06:30 to 2026-12-27 16:00), "
        f"where soil moisture varies little (std {te_std:.2f} pct-pts), so R^2 is a harsh/volatile "
        "summary there.  MAE and RMSE in percentage points are the primary comparison.",
    ]
    with open(RESULTS / "model_comparison.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    # ---------------- figures ----------------
    te = split == "test"
    labels = [data["timestamp"][j[k]].strftime("%m-%d %H:%M") for k in np.where(te)[0]]

    line_chart(
        FIGURES / "fig06_model_comparison.png",
        "12-hour-ahead soil-moisture forecast - model comparison (test set)",
        labels,
        [
            {"name": "Actual", "values": y_true_pct[te].tolist(), "color": "#222222", "width": 3},
            {"name": "Persistence", "values": persistence_pct[te].tolist(),
             "color": "#9e9e9e", "width": 2, "dash": True},
            {"name": "Linear regression", "values": (pred_lin_norm[te] * scale + data["soil_min"]).tolist(),
             "color": "#1f77b4", "width": 2},
            {"name": "LSTM (NumPy)", "values": (pred_lstm_norm[te] * scale + data["soil_min"]).tolist(),
             "color": "#d62728", "width": 3},
        ],
        y_label="Soil moisture (% VWC)",
        footnote="Test set = 68 forecast origins; each point predicts 12 h ahead.",
        x_tick_count=8,
    )

    scatter_plot(
        FIGURES / "fig07_actual_vs_predicted_scatter.png",
        "Test-set actual vs predicted soil moisture (12 h ahead)",
        [
            {"name": "Linear regression", "x": y_true_pct[te].tolist(),
             "y": (pred_lin_norm[te] * scale + data["soil_min"]).tolist(),
             "color": "#1f77b4", "radius": 4},
            {"name": "LSTM (NumPy)", "x": y_true_pct[te].tolist(),
             "y": (pred_lstm_norm[te] * scale + data["soil_min"]).tolist(),
             "color": "#d62728", "radius": 4},
        ],
        x_label="Actual soil moisture (% VWC)",
        y_label="Predicted soil moisture (% VWC)",
        footnote="Solid grey line is y = x (ideal).",
    )

    # training / validation loss curve (milli-MSE scale for readability)
    hist_path = RESULTS / "lstm_history.csv"
    with open(hist_path, newline="", encoding="utf-8") as fh:
        hist = list(csv.DictReader(fh))
    epochs = [r["epoch"] for r in hist]
    tr_loss = [float(r["train_mse"]) * 1000 for r in hist]
    va_loss = [float(r["val_mse"]) * 1000 for r in hist]
    best_ep = out["model_metadata"].get("lstm", {}).get("best_epoch", "")
    line_chart(
        FIGURES / "fig05_lstm_loss.png",
        "LSTM training and validation MSE (12 h soil-moisture forecast)",
        epochs,
        [
            {"name": "Train MSE", "values": tr_loss, "color": "#1f77b4", "width": 2},
            {"name": "Validation MSE", "values": va_loss, "color": "#d62728", "width": 2},
        ],
        y_label="MSE (x 1e-3, normalised soil moisture)",
        y_range=(0.0, max(max(tr_loss), max(va_loss)) * 1.08),
        x_tick_count=8,
        footnote=f"Best validation epoch = {best_ep} (early stopping restored those weights).",
    )

    print("Wrote results/metrics.json, model_comparison.csv/.md, fig05, fig06, fig07.")


if __name__ == "__main__":
    main()
