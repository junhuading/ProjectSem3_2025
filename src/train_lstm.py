#!/usr/bin/env python3
"""Train a lightweight from-scratch LSTM for 12-hour-ahead soil-moisture forecast.

Input : 24 consecutive normalised soil-moisture samples (12 h history)
Output: normalised soil moisture 24 samples (12 h) later.
Training uses the training split only; the validation split drives early
stopping; the test split is touched only for final reporting.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from data_utils import (FIGURES, HORIZON, RESULTS, ROOT, WINDOW, build_windows,
                        load_processed, metrics_pct)
from lstm_numpy import LSTMRegressor


def make_xy(data, windows):
    i = windows["history_end"]
    j = windows["target"]
    X = np.stack([data["soil_norm"][k - windows["window"] + 1: k + 1] for k in i])
    X = X[:, :, None]  # (N, T, 1)
    y = data["soil_norm"][j]
    return X, y


def mse(a, b):
    return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))


def train_model(model, Xtr, ytr, Xval, yval, *, epochs=400, batch_size=32,
                lr=0.01, patience=60, seed=20261220, verbose=True):
    rng = np.random.default_rng(seed)
    model.init_adam()
    n = Xtr.shape[0]
    history = []
    best_val = float("inf")
    best_params = model.get_params()
    best_epoch = 0
    wait = 0
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            _, grads, _ = model.loss_and_grads(Xtr[idx], ytr[idx])
            model.adam_step(grads, lr=lr)
        train_loss = mse(model.predict(Xtr), ytr)
        val_loss = mse(model.predict(Xval), yval)
        history.append((epoch, train_loss, val_loss))
        if val_loss < best_val - 1e-9:
            best_val = val_loss
            best_epoch = epoch
            best_params = model.get_params()
            wait = 0
        else:
            wait += 1
        if verbose and (epoch == 1 or epoch % 25 == 0 or epoch == epochs):
            print(f"epoch {epoch:3d}  train_mse={train_loss:.6f}  val_mse={val_loss:.6f}"
                  f"  best={best_val:.6f}@{best_epoch}")
        if wait >= patience:
            if verbose:
                print(f"early stop at epoch {epoch}; best epoch {best_epoch}")
            break
    model.set_params(best_params)
    return history, best_epoch, best_val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--out-dir", default=str(RESULTS))
    ap.add_argument("--fig-dir", default=str(FIGURES))
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    fig = Path(args.fig_dir); fig.mkdir(parents=True, exist_ok=True)

    data = load_processed()
    windows = build_windows(data)
    X, y = make_xy(data, windows)
    split = windows["split"]
    i = windows["history_end"]; j = windows["target"]

    tr = split == "train"; va = split == "val"; te = split == "test"
    print(f"windows: total={len(X)}  train={tr.sum()}  val={va.sum()}  test={te.sum()}  "
          f"input={X.shape[1:]}  hidden={args.hidden}")

    model = LSTMRegressor(input_dim=1, hidden_dim=args.hidden, seed=args.seed)
    history, best_epoch, best_val = train_model(
        model, X[tr], y[tr], X[va], y[va],
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        patience=args.patience, seed=args.seed)
    pred = model.predict(X)

    metrics = {}
    for name, mask in (("train", tr), ("val", va), ("test", te)):
        metrics[name] = metrics_pct(y[mask], pred[mask], data)
        print(f"{name:5s}: n={mask.sum():3d}  MAE={metrics[name]['mae_pct']:.3f} pct-pts  "
              f"RMSE={metrics[name]['rmse_pct']:.3f}  R2={metrics[name]['r2']:.4f}")

    # save history + model
    with open(out / "lstm_history.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch", "train_mse", "val_mse"])
        for epoch, a, b in history:
            w.writerow([epoch, f"{a:.8f}", f"{b:.8f}"])
    (ROOT / "models").mkdir(exist_ok=True)
    np.savez_compressed(ROOT / "models" / "lstm_weights.npz",
                        W=model.W, b=model.b, W_out=model.W_out, b_out=model.b_out)
    meta = {
        "model": "LSTM (NumPy from scratch)",
        "input": "normalised soil moisture, 24 steps (12 h)",
        "output": "normalised soil moisture at t+24 steps (12 h)",
        "hidden_dim": args.hidden,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_mse": round(float(best_val), 8),
        "lr": args.lr,
        "batch_size": args.batch_size,
        "patience": args.patience,
        "seed": args.seed,
        "split_metrics": metrics,
        "history_file": "results/lstm_history.csv",
    }
    with open(out / "metrics_lstm.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    scale = data["soil_max"] - data["soil_min"]
    with open(out / "predictions_lstm.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["history_end_index", "target_index", "timestamp", "split",
                    "actual_norm", "pred_norm", "actual_pct", "pred_pct"])
        for k in range(len(i)):
            w.writerow([
                int(i[k]), int(j[k]), data["timestamp"][j[k]].strftime("%Y-%m-%d %H:%M:00"),
                split[k], f"{y[k]:.6f}", f"{pred[k]:.6f}",
                f"{y[k] * scale + data['soil_min']:.3f}",
                f"{pred[k] * scale + data['soil_min']:.3f}",
            ])
    print(f"Wrote predictions_lstm.csv, metrics_lstm.json, lstm_history.csv, models/lstm_weights.npz")


if __name__ == "__main__":
    main()
