# Model comparison (12 h ahead, soil moisture)

Chronological split: train / val / test = 155 / 67 / 68 targets.

| Model | Split | n | MAE (pct-pts) | RMSE (pct-pts) | R^2 |
|---|---|---:|---:|---:|---:|
| persistence | train | 155 | 4.969 | 5.327 | 0.585 |
| persistence | val | 67 | 2.253 | 2.510 | -1.362 |
| persistence | test | 68 | 1.314 | 1.507 | -1.019 |
| linear_regression | train | 155 | 0.445 | 0.516 | 0.996 |
| linear_regression | val | 67 | 0.427 | 0.478 | 0.914 |
| linear_regression | test | 68 | 0.489 | 0.587 | 0.694 |
| lstm_numpy | train | 155 | 1.124 | 1.339 | 0.974 |
| lstm_numpy | val | 67 | 0.544 | 0.614 | 0.859 |
| lstm_numpy | test | 68 | 0.610 | 0.731 | 0.525 |

The test window covers the dry end of the recording (2026-12-26 06:30 to 2026-12-27 16:00), where soil moisture varies little (std 1.06 pct-pts), so R^2 is a harsh/volatile summary there.  MAE and RMSE in percentage points are the primary comparison.
