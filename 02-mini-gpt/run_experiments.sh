#!/usr/bin/env bash
# Assignment 2 end-to-end pipeline:
#   data (if missing) -> sanity checks -> 8 training runs -> results table + figures
#   -> checkpoint reload check -> PDF report
# Runs that already finished (history.json has "completed": true) are skipped, so the
# script can simply be re-run after an interruption.
#
# Usage:   bash run_experiments.sh                          # uses `python` on PATH
#          PYTHON=/path/to/python EPOCHS=5 bash run_experiments.sh
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
EPOCHS="${EPOCHS:-5}"

[ -f data/train_tokens.pt ] || "$PY" prepare_data.py
"$PY" sanity_checks.py --out results/sanity_checks.json

run() {   # run <name> [train.py overrides...]; everything not overridden uses the baseline
  local name="$1"; shift
  if grep -qs '"completed": true' "runs/$name/history.json"; then
    echo "[skip] $name already completed"
    return
  fi
  mkdir -p "runs/$name"
  "$PY" train.py --run-name "$name" --epochs "$EPOCHS" "$@" 2>&1 | tee "runs/$name/train.log"
}

# One hyperparameter changed at a time. Baseline: lr 1e-3, batch 32, 2 layers, 128-dim, seq 128.
run baseline
run lr_5e-4  --lr 5e-4
run bs_16    --batch-size 16
run bs_64    --batch-size 64
run layers_1 --n-layer 1
run emb_64   --n-embd 64
run emb_256  --n-embd 256
run seq_64   --seq-len 64 --batch-size 64    # 64 x 64 = same 4,096 tokens per step as the baseline

"$PY" analyze_results.py                     # results table, figures, best run -> mini_gpt_checkpoint.pt
"$PY" evaluate.py --out results/checkpoint_reload.json
"$PY" generate_report.py
