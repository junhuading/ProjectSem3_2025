#!/usr/bin/env python3
"""Shared paths, CSV loading, window construction and metric helpers."""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

WINDOW = 24          # 24 samples x 30 min = 12 h of history
HORIZON = 24         # 24 samples x 30 min = 12 h ahead forecast
SAMPLE_MINUTES = 30


def load_processed(path: Path | str | None = None) -> dict:
    """Load the processed CSV and return plain Python/NumPy arrays."""
    path = Path(path) if path else DATA_PROCESSED / "soil_moisture_processed.csv"
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    def col(name, *, allow_blank=False):
        out = []
        for r in rows:
            v = r.get(name, "")
            if v == "" or v is None:
                if allow_blank:
                    out.append(np.nan)
                else:
                    raise ValueError(f"unexpected blank in column {name}")
            else:
                out.append(float(v))
        return np.asarray(out, dtype=float)

    data = {
        "timestamp": [datetime.fromisoformat(r["timestamp"]) for r in rows],
        "split": [r["split"] for r in rows],
        "raw": col("soil_moisture_pct_raw", allow_blank=True),
        "outlier": col("soil_moisture_outlier_flag"),
        "soil": col("soil_moisture_pct_clean"),
        "temp": col("air_temperature_c"),
        "rh": col("air_humidity_pct"),
        "soil_norm": col("soil_moisture_norm"),
        "temp_norm": col("air_temperature_norm"),
        "rh_norm": col("air_humidity_norm"),
    }
    with open(RESULTS / "data_quality.json", encoding="utf-8") as fh:
        data["quality"] = json.load(fh)
    data["soil_min"] = float(data["quality"]["normalization"]["soil_moisture_pct_clean"]["min"])
    data["soil_max"] = float(data["quality"]["normalization"]["soil_moisture_pct_clean"]["max"])
    return data


def build_windows(data: dict, window: int = WINDOW, horizon: int = HORIZON) -> dict:
    """Return index arrays for every (history window -> 12 h target) sample.

    history_end i uses samples [i-window+1 .. i] and predicts target i+horizon.
    The split is assigned by the *target* time, avoiding leakage from future.
    """
    n = len(data["soil"])
    history_end = np.arange(window - 1, n - horizon, dtype=int)
    target = history_end + horizon
    splits = [data["split"][j] for j in target]
    return {
        "history_end": history_end,
        "target": target,
        "split": np.asarray(splits),
        "window": window,
        "horizon": horizon,
    }


def metrics(y_true, y_pred) -> dict:
    """MAE, RMSE and R^2 in the units supplied (no scaling)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2}


def metrics_pct(y_true_norm, y_pred_norm, data: dict) -> dict:
    """Metrics expressed in soil-moisture percentage points."""
    scale = data["soil_max"] - data["soil_min"]
    m = metrics(y_true_norm, y_pred_norm)
    return {
        "mae_pct": round(m["mae"] * scale, 4),
        "rmse_pct": round(m["rmse"] * scale, 4),
        "r2": round(m["r2"], 4),
        "n": int(len(y_true_norm)),
    }


def fmt_time(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:00")
