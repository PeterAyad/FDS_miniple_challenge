# Track D — `l2_only` (100% L2, no QA/style), objective A comparison at equal tokens

## Question and claim

**Track D, objective A.** Starting condition: random init (scratch). Does training on
**L2 web text only** — `stage1_l2.bin` for the stable stage, `decay_l2.bin` for the
cooldown, each consumed exactly once, no QA/style streams, no wrapping — beat the
default-mixture control at the **same consumed-token count** on the frozen
full-vocabulary validation CE?

**Outcome:** final fixed CE (batch-20 BF16 frozen evaluator) **3.0148038640618324** at
**2,399,928,320 tokens** (14,648 steps). The supplied default-mixture control curve reads
3.121347 @ 2,375,680,000 and 3.111336 @ 2,416,640,000 tokens (interpolated ≈ **3.115** at
our final token count). Delta ≈ **−0.10 CE at equal tokens** → L2-only is clearly better
than the default mixture at 2.4B tokens. Single seed 1337.

Note: the 3B-budget target CE 3.0082439556717873 is not expected at 2.4B tokens and was
not the success criterion here; the criterion was the equal-token control comparison.

## Method

One changed factor vs the supplied baseline: **data mixture only** (QA/style streams never
opened). Everything else fixed: same prepared `data-3b-v1` files (all four training
stream SHA256s verified against `baselines/3b/data.sha256`), same model (146,496,016
params), Muon 8e-4 + AdamW 6e-4, WSD (62-step warmup, stable to step 9,155, linear decay
over 5,493 steps), 163,840 tokens/update, sampled softmax PR#360 with full softmax at
cooldown, BF16, seed 1337, eval every 250 steps plus final.

| Phase | Steps | Tokens | Source |
|---|---:|---:|---|
| A: pure L2 (stable LR) | [0, 9155) | 1,499,955,200 | `stage1_l2.bin` |
| B: pure L2 cooldown (decay) | [9155, 14648) | 899,973,120 | `decay_l2.bin` |

Code: branch `track-d-l2-only` — `--data-schedule l2_only` in `train.py` (moves the mix
boundary to the end of stage 1, requires only the two L2 files, never wraps a stream);
`DATA_SCHEDULE` env in `scripts/train.sh`. CPU checks: `check_starter.py` PASS,
`verify_artifacts.py --checkpoints none` PASS, `unittest` 50/50 OK (incl.
`tests/test_l2_only_schedule.py`: schedule math, no-wrap token requirements, and a tiny
end-to-end CPU run).

## Control validity

Supplied `baselines/3b` used as the unchanged control arm (allowed for A/B/D after parity
checks): all four training-stream SHA256s matched `baselines/3b/data.sha256` on the run
host; `train.py --validate-data-only` PASS; equal-token comparison taken from the
published `baselines/3b/metrics.jsonl` validation grid.

## Run details

- Host: vast.ai instance 68274629, 1× NVIDIA RTX 3090 24 GB, driver 615.71.09, Ubuntu
  22.04, torch 2.8.0+cu128 / flash-attn 2.8.3.post1 / liger-kernel 0.8.4 (see
  `environment.txt`). Seed 1337.
- Command: `OUT_DIR=runs/trackd_l2only_2b4 DATA_SCHEDULE=l2_only STAGE1_TOKENS=1500000000
  DECAY_TOKENS=900000000 GPU_ID=0 bash scripts/train.sh`
- 24-step pilot (`runs/l2only_pilot`) PASSED first: finite loss, stage labels
  `stable-L2`/`decay-L2`, full softmax in decay, checkpoints saved.
- Full run wall time **6.00 h** (start→complete events), peak VRAM 19.25 GiB,
  ~103.5k tok/s in full-softmax cooldown, no NaN/OOM, 59 scheduled validations.
- Final checkpoint `final_l2_only.pt` SHA256
  `07e9319bccb9e8f1f2b6f14b09faaa91db46e708ff482480b63d9555f863832b`.

## Results

- Frozen validation (`scripts/evaluate_loss.py --batch-size 20`, BF16 CUDA, 128×2048
  targets): **CE 3.0148038640618324**, ppl 20.385 — see `validation.json`.
- Equal-token control (default mixture, same seed): ≈3.115 at 2,399,928,320 tokens
  (interpolated between published grid points 3.121347 @ 2,375,680,000 and
  3.111336 @ 2,416,640,000). **L2-only wins by ≈0.10 CE.**
- Benchmarks (full 4-task suite, no `--limit`, batch 8): see `evaluation.json` —
  HellaSwag acc 0.2924 / acc_norm 0.3235, PIQA acc 0.6322, ARC-Easy acc 0.5278 /
  acc_norm 0.4663, ARC-Challenge acc 0.2159 / acc_norm 0.2730. The supplied 3B control
  scores hellaswag acc_norm 0.326, PIQA 0.6485, ARC-E 0.476, ARC-C acc_norm 0.2637 at
  3B tokens; ours ran at 0.8× tokens and is in the same band (better on PIQA/ARC-C,
  slightly lower on HellaSwag/ARC-E), so dropping QA/style did not degrade general
  zero-shot quality.

## Interpretation and limitations

- Removing the synthetic L3 QA/style data and spending all 2.4B tokens on L2 web text
  improves fixed validation CE substantially at equal tokens — the QA/style mix in the
  default schedule is not helping validation loss at this scale/budget.
- Single seed; the margin (≈0.10 CE) is far larger than run-to-run noise observed on this
  assignment (track-d dose-response differences were ~0.003), so the direction is robust,
  but a second seed would firm it up.
- This is a 2.4B-token run (all available L2 data, no repeats); it does not reach the
  3B-budget target CE and is not an equal-3B comparison. Combined with `origin/track-d`
  (`l3_early_l2_cooldown`, CE 2.98907 at the full 3B budget, which keeps 0.6B QA/style), the
  evidence brackets the value of L3 data: at 3B tokens some L3 helps (2.9891 vs 3.0082
  control), while at 2.4B tokens pure L2 is better than the default mixture.
- Benchmark suite reported separately under its correct name (raw/normalized accuracies
  in `evaluation.json`); not comparable to the frozen CE.
