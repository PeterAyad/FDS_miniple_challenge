# Reproduce — Track D `l3_early_l2_cooldown` full run

Commit: `e80c2dd662e0921627cbd46da7ae5254cda32a6a` (branch `track-d`). Patch: `track_d.patch` (next to this file; `git diff main..e80c2dd`).

## Environment (used for the run)

- Vast.ai on-demand instance `64428521`: 1× NVIDIA GeForce RTX 3090 (24 GB), driver 580.126.09, CUDA 12.8, host AMD EPYC 7532 32-Core, ~128 GB RAM, 80 GB disk.
- Python 3.12.16; key packages (`environment.txt`): torch 2.8.0+cu128, flash-attn 2.8.3.post1, liger-kernel 0.8.4, numpy 2.5.5, tokenizers 0.23.3, lm_eval 0.4.13 (installed for benchmarks).

## Setup (on box)

```bash
git clone https://github.com/spindro/miniple-challenge.git miniple-challenge
cd miniple-challenge
git fetch /root/track-d.bundle track-d:track-d   # or: git checkout track-d
git checkout track-d
git rev-parse HEAD   # must be e80c2dd662e0921627cbd46da7ae5254cda32a6a
bash scripts/install.sh        # creates .venv, installs torch/flash-attn/liger
. .venv/bin/activate
pip install lm_eval            # for scripts/evaluate.py only
python scripts/download_data.py
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)
```

## Full training run (the reported run)

```bash
tmux new -s full
cd /root/miniple-challenge && . .venv/bin/activate
OUT_DIR=runs/trackd_l3early_3b \
DATA_SCHEDULE=l3_early_l2_cooldown \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/train.sh
```

No stage1/decay/mix/warmup token overrides — this uses the default 3B recipe (18,310 steps, 2,999,910,400 tokens, seed 1337). Env `DATA_SCHEDULE=l3_early_l2_cooldown` selects the variant (default is `baseline`).

## Evaluation (post-run, on box)

```bash
. .venv/bin/activate
# fixed-protocol CE (batch 20 BF16)
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_loss.py \
  --checkpoint runs/trackd_l3early_3b/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 20 --device cuda --dtype bf16 \
  --out runs/trackd_l3early_3b/validation.json

# 4-task benchmark (no --limit)
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py \
  --checkpoint runs/trackd_l3early_3b/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 8 \
  --tasks hellaswag piqa arc_easy arc_challenge \
  --out runs/trackd_l3early_3b/evaluation.json

# plot (local, matplotlib)
python scripts/plot_track_d.py \
  --candidate runs/trackd_l3early_3b/metrics.jsonl \
  --baseline baselines/3b/metrics.jsonl \
  --out runs/trackd_l3early_3b/track_d_plot.png \
  --csv runs/trackd_l3early_3b/track_d_curve.csv
```

## Final model

- `final_l3_mix.pt` (1,407,274,183 bytes), sha256 `1f395762aaaee69a370785cc9d8b1ef501c3cf02ca1453f341d2a48b63f82446`.
- Load: `torch.load(path, map_location="cpu", weights_only=False)`; config via `MiniPLEConfig.from_checkpoint(state["model_config"])`; weights `state["model"]`; step `state["step"]`. See `scripts/evaluate_loss.py` for the reference loading path.

## Key outputs (this directory)

`final_l3_mix.pt`, `metrics.jsonl`, `train.log`, `validation.json`, `evaluation.json`, `environment.txt`, `result.json`, `REPORT.md`, `track_d_plot.png`, `track_d_curve.csv`, `track_d.patch`, `status`.
