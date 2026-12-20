#!/usr/bin/env python3
"""A tiny LSTM regressor implemented from scratch in NumPy.

Only the operations needed for this project are implemented: one LSTM layer
(optionally stacked via repeated application is NOT needed here), a linear
output layer, MSE loss, analytic back-propagation through time, gradient
clipping and Adam.  This keeps the project runnable on the Raspberry Pi
without PyTorch/TensorFlow.

Gate ordering in the weight matrix: input, forget, candidate, output.
Initial forget-gate bias is set to 1.0 (a standard LSTM trick that helps
remember the drying trend).
"""
from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


class LSTMRegressor:
    def __init__(self, input_dim: int = 1, hidden_dim: int = 32, seed: int = 20261220):
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        rng = np.random.default_rng(seed)
        limit = np.sqrt(6.0 / (self.input_dim + self.hidden_dim))
        self.W = rng.uniform(-limit, limit, (self.input_dim + self.hidden_dim, 4 * self.hidden_dim))
        self.b = np.zeros(4 * self.hidden_dim)
        self.b[self.hidden_dim:2 * self.hidden_dim] = 1.0  # forget-gate bias
        self.W_out = rng.uniform(-limit, limit, (self.hidden_dim, 1))
        self.b_out = np.zeros(1)
        self._opt = None

    # ------------------------------------------------------------------ params
    def params(self) -> list[np.ndarray]:
        return [self.W, self.b, self.W_out, self.b_out]

    def set_params(self, params):
        self.W, self.b, self.W_out, self.b_out = [np.array(p, copy=True) for p in params]

    def get_params(self):
        return [np.array(p, copy=True) for p in self.params()]

    # ----------------------------------------------------------------- forward
    def forward(self, X: np.ndarray, cache: bool = False):
        """X: (batch, timesteps, input_dim) -> yhat (batch,)."""
        X = np.asarray(X, dtype=float)
        B, T, D = X.shape
        H = self.hidden_dim
        h = np.zeros((B, H))
        c = np.zeros((B, H))
        caches = [] if cache else None
        for t in range(T):
            x_t = X[:, t, :]
            h_prev = h
            c_prev = c
            z = np.concatenate([x_t, h_prev], axis=1) @ self.W + self.b
            i = sigmoid(z[:, :H])
            f = sigmoid(z[:, H:2 * H])
            g = np.tanh(z[:, 2 * H:3 * H])
            o = sigmoid(z[:, 3 * H:])
            c = f * c_prev + i * g
            tc = np.tanh(c)
            h = o * tc
            if cache:
                caches.append((x_t, h_prev, i, f, g, o, c_prev, c, tc))
        yhat = (h @ self.W_out + self.b_out).reshape(-1)
        if cache:
            return yhat, h, caches
        return yhat

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X, cache=False)

    # ------------------------------------------------------------ loss / grads
    def loss_and_grads(self, X: np.ndarray, y: np.ndarray):
        yhat, h_last, caches = self.forward(X, cache=True)
        y = np.asarray(y, dtype=float).reshape(-1)
        B = X.shape[0]
        diff = yhat - y
        loss = float(np.mean(diff ** 2))
        dyp = (2.0 * diff / B).reshape(-1, 1)      # dL/dyhat
        dW_out = h_last.T @ dyp
        db_out = np.sum(dyp, axis=0)
        dh = dyp @ self.W_out.T                    # dL/dh_T
        dc = np.zeros_like(dh)
        H = self.hidden_dim
        D = self.input_dim
        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)
        for t in reversed(range(X.shape[1])):
            x_t, h_prev, i, f, g, o, c_prev, c, tc = caches[t]
            do = dh * tc
            dc_t = dh * o * (1.0 - tc ** 2) + dc
            di = dc_t * g
            df = dc_t * c_prev
            dg = dc_t * i
            dz = np.concatenate([
                di * i * (1.0 - i),
                df * f * (1.0 - f),
                dg * (1.0 - g ** 2),
                do * o * (1.0 - o),
            ], axis=1)
            dW += np.concatenate([x_t, h_prev], axis=1).T @ dz
            db += np.sum(dz, axis=0)
            dh = (dz @ self.W.T)[:, D:]
            dc = dc_t * f
        return loss, [dW, db, dW_out, db_out], yhat

    # ---------------------------------------------------------------- optimizer
    def init_adam(self):
        self._opt = {
            "m": [np.zeros_like(p) for p in self.params()],
            "v": [np.zeros_like(p) for p in self.params()],
            "t": 0,
        }

    def adam_step(self, grads, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8, clip_norm=5.0):
        if self._opt is None:
            self.init_adam()
        # global gradient-norm clip
        norm = float(np.sqrt(sum(float(np.sum(g ** 2)) for g in grads)))
        if norm > clip_norm:
            scale = clip_norm / (norm + 1e-12)
            grads = [g * scale for g in grads]
        self._opt["t"] += 1
        t = self._opt["t"]
        params = self.params()
        for k, (p, g) in enumerate(zip(params, grads)):
            m = self._opt["m"][k]
            v = self._opt["v"][k]
            m *= beta1
            m += (1 - beta1) * g
            v *= beta2
            v += (1 - beta2) * (g ** 2)
            mhat = m / (1 - beta1 ** t)
            vhat = v / (1 - beta2 ** t)
            p -= lr * mhat / (np.sqrt(vhat) + eps)
            self._opt["m"][k] = m
            self._opt["v"][k] = v
        self.W, self.b, self.W_out, self.b_out = params
