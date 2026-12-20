#!/usr/bin/env bash
# Reproduce the whole Raspberry Pi side of Project Semester 3.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
echo "==> [1/5] simulate data"
"$PYTHON" src/simulate_data.py
echo "==> [2/5] preprocess + EDA"
"$PYTHON" src/preprocess.py
echo "==> [3/5] linear regression"
"$PYTHON" src/train_linear.py
echo "==> [4/5] LSTM (NumPy)"
"$PYTHON" src/train_lstm.py
echo "==> [5/5] evaluate + comparison figures"
"$PYTHON" src/evaluate.py
echo
echo "All done.  See results/model_comparison.md and figures/."
