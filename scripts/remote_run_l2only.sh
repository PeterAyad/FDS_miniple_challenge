#!/usr/bin/env bash
# Pilot -> full L2-only run -> frozen eval + benchmarks. Run after setup2 completes.
set -uo pipefail
cd /root/miniple
source .venv/bin/activate
export GPU_ID=0 CUDA_VISIBLE_DEVICES=0

echo "=== PILOT: 24-step l2_only run ==="
OUT_DIR=runs/l2only_pilot DATA_SCHEDULE=l2_only \
  STAGE1_TOKENS=2949120 DECAY_TOKENS=983040 MIX_START_TOKENS=2293760 WARMUP_TOKENS=327680 \
  bash scripts/train.sh
PILOT_STATUS=$(cat runs/l2only_pilot/status 2>/dev/null || echo missing)
echo "pilot status: $PILOT_STATUS"
tail -5 runs/l2only_pilot/train.log
if [[ "$PILOT_STATUS" != "complete" ]]; then
  echo "PILOT_FAILED"; exit 1
fi
echo "PILOT_OK"

echo "=== FULL RUN: l2_only, 14,648 steps / 2,399,928,320 tokens ==="
OUT_DIR=runs/trackd_l2only_2b4 DATA_SCHEDULE=l2_only \
  STAGE1_TOKENS=1500000000 DECAY_TOKENS=900000000 \
  bash scripts/train.sh
echo "full status: $(cat runs/trackd_l2only_2b4/status 2>/dev/null || echo missing)"

echo "=== FROZEN VALIDATION EVAL (batch 20 BF16) ==="
python scripts/evaluate_loss.py \
  --checkpoint runs/trackd_l2only_2b4/final_l2_only.pt \
  --data-dir baselines/validation --batch-size 20 \
  --out runs/trackd_l2only_2b4/validation.json

echo "=== BENCHMARKS (full 4-task suite, no limit) ==="
python -m pip install -q -r requirements-eval.txt
python scripts/evaluate.py \
  --checkpoint runs/trackd_l2only_2b4/final_l2_only.pt \
  --data-dir baselines/validation --batch-size 8 \
  --out runs/trackd_l2only_2b4/evaluation.json

echo "=== PLOTS ==="
python loss_plots.py runs/trackd_l2only_2b4 || true

echo "RUN_ALL_DONE"
