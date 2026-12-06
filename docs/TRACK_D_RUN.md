# Track D Run: `l3_early_l2_cooldown` (data-order only)

## Hypothesis (falsifiable)

Moving the L3 QA/style mixture earlier (into the stable-LR stage) and using pure L2 for the final cooldown will improve or match the fixed validation CE at the same 2,999,910,400-token budget, because the model gets L3 instruction/style exposure while LR is still high but consolidates on core L2 during cooldown.

This is a **data-order** change only (Track D). It is not an architecture/optimizer/loss change.

## Control (and validity condition)

- Control: supplied `baselines/3b` final/reference metrics (A/B control allowed without retraining only after parity checks).
- Required before using the control: all four full training-stream SHA256s match `baselines/3b/data.sha256`:
  ```bash
  (cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)
  ```
- Frozen artifacts must remain unchanged (`baselines/validation/val_l2.bin`, `baselines/validation/tokenizer.json`; verify with `python3 scripts/verify_artifacts.py --checkpoints none`).
- Same source order/mixture/token accounting/seed 1337 as control only in the sense of **total per-file token consumption**; the **within-run order** is intentionally changed by this variant (that is the independent variable). This is a Track D experiment; report it as data-order/curriculum change.
- Comparison is valid only against the same frozen evaluation protocol (128x2048, full-vocab next-token CE, batch-20 BF16 for the reference number).

## Changed variable (one factor)

`--data-schedule l3_early_l2_cooldown` (or `DATA_SCHEDULE=l3_early_l2_cooldown` for `scripts/train.sh`).

Everything else fixed: same prepared source files, same per-file token consumption, same LR schedule (warmup/stable/decay boundaries by step), same sampled-softmax PR#360 schedule and `--full-softmax-at-decay`, same seed 1337, same model/optimizer/loss/validation, same effective batch 163,840.

## Phase table (real 3B config: 18,310 steps, 163,840 tok/step)

| Phase | Step range (0-based) | Tokens | Source order | L2 source file |
|---|---:|---:|---|---|
| A: L2 only | [0, 5493) = [0, 899,973,120 tok) | 899,973,120 | 100% L2 | `stage1_l2.bin` (sequential) |
| B: L3 early mix window | [5493, 12817) = [899,973,120, 2,099,906,560 tok) | 1,199,933,440 | pattern `(l2,l2,qa,style)` repeating (50/25/25) | L2 slots read from `stage1_l2.bin` continuing sequentially (same loader object/state) |
| C: pure L2 cooldown | [12817, 18310) = [2,099,906,560, 2,999,910,400 tok) | 900,003,840 | 100% L2 | `decay_l2.bin` (sequential) |

Window computation (generic): `L3_mb = total qa+style microbatches the baseline would consume` (from baseline pattern counts); `window_mb = 2*L3_mb`; `W = stage1_steps - window_mb/grad_accum`. Divisibility required: `window_mb % grad_accum == 0` and `window_mb % 4 == 0` (cooldown pattern). Also `W > warmup_steps`.

For real 3B config this gives: `W=5493`, window=`7324` steps, `L3_mb=14648`, `window_mb=29296`.

## Per-file microbatch totals (must be identical to baseline)

| File | Microbatches | Tokens (microbatch*40960) |
|---|---:|---:|
| `stage1_l2.bin` | 36,620 | 1,499,955,200 |
| `decay_l2.bin` | 21,972 | 899,973,120 |
| `decay_l3_qa.bin` | 7,324 | 299,991,040 |
| `decay_l3_style.bin` | 7,324 | 299,991,040 |

These are asserted by `build_data_schedule_plan()` and by `tests/test_data_schedule.py`. The dry-run confirms them:

```bash
python3 scripts/print_data_schedule.py --data-schedule l3_early_l2_cooldown --compare-baseline
```

## Expected metric / refutation

- Primary metric (Track A objective): final full-vocabulary next-token CE on frozen `baselines/validation/val_l2.bin` (128x2048), evaluated by `scripts/evaluate_loss.py` with batch 20, BF16/CUDA.
- Control reference: `3.0082439556717873` (supplied 3B baseline, batch-20 BF16).
- Expected direction: lower or equal CE at equal tokens.
- Refutation / no-support: final CE >= control by a margin larger than run-to-run/evaluator variability, or no improvement with clear training instability; also refuted if any per-file total/hash/loader-boundary check fails.

## CPU dry-run (no model/GPU/data reads)

```bash
python3 scripts/print_data_schedule.py --data-schedule l3_early_l2_cooldown --compare-baseline
# or via train.py on a prepared data dir (also validates data refs):
python3 train.py --data-dir data/ultrafineweb_3b --data-schedule l3_early_l2_cooldown --print-data-schedule
```

## Pilot (GPU, ~seconds to minutes; passes all 3 phase transitions)

Purpose: confirm the schedule runs end-to-end on real data, writes metrics/checkpoints, and crosses A->B->C. This is a tiny token-budget pilot (not a quality result).

Verified dry-run numbers (all divisibility checks pass, all 3 phases present):
- `STAGE1_TOKENS=2949120` (18 steps)
- `DECAY_TOKENS=983040` (6 steps)
- `MIX_START_TOKENS=2293760` (14 steps, baseline arg; variant effective W=10)
- `WARMUP_TOKENS=327680` (2 steps)
- total 24 steps = 3,932,160 tokens

```bash
GPU_ID=<free-gpu> OUT_DIR=runs/trackd_l3early_pilot \
  DATA_SCHEDULE=l3_early_l2_cooldown \
  STAGE1_TOKENS=2949120 DECAY_TOKENS=983040 MIX_START_TOKENS=2293760 WARMUP_TOKENS=327680 \
  bash scripts/train.sh
```

Before launching: check GPU is free (`nvidia-smi`), confirm data hashes, and use a fresh OUT_DIR. The launcher enforces the output lock / existing-run guard.

Notes: this pilot uses the same micro/seq/accum geometry as default but tiny token budgets; it will trigger validation only at final step with default eval interval (250 > 24) unless you pass a different `--eval-interval` via a code/config change (do not invent launcher flags). The final step always evaluates. For an extra mid-run validation, run `python3 train.py ... --eval-interval 10` directly (inspect args first) in an isolated OUT_DIR after manual preflight; the standard launcher does not forward eval interval.

## Full run (GPU, budgeted)

Only after pilot is inspected and a GPU allocation is confirmed.

```bash
GPU_ID=<free-gpu> OUT_DIR=runs/trackd_l3early_3b DATA_SCHEDULE=l3_early_l2_cooldown bash scripts/train.sh
```

This keeps the default 3B token budget/schedule/seed and only changes data order.

## Post-run evaluation / plotting

Flags below match the actual script interfaces (`python3 scripts/evaluate_loss.py --help`, `python3 scripts/evaluate.py --help`) and the SETUP.md section 7 forms.

```bash
# Fixed-protocol CE (candidate). Batch 20 matches original monitoring geometry; record batch if changed.
CUDA_VISIBLE_DEVICES=0 python3 scripts/evaluate_loss.py \
  --checkpoint runs/trackd_l3early_3b/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 20 \
  --out runs/trackd_l3early_3b/validation.json

# Full 4-task benchmark suite (omit --limit for reported scores).
# evaluate.py auto-selects CUDA when available; it does not take --device/--dtype flags.
CUDA_VISIBLE_DEVICES=0 python3 scripts/evaluate.py \
  --checkpoint runs/trackd_l3early_3b/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 8 \
  --out runs/trackd_l3early_3b/evaluation.json

# Plot candidate vs baseline CE curve + data boundaries (CSV included).
# Reads real metrics.jsonl events: "train" and "validation" (full_vocabulary), fields tokens/loss/step.
python3 scripts/plot_track_d.py \
  --candidate runs/trackd_l3early_3b/metrics.jsonl \
  --baseline baselines/3b/metrics.jsonl \
  --out runs/trackd_l3early_3b/track_d_plot.png \
  --csv runs/trackd_l3early_3b/track_d_curve.csv
```

## What to record

- source commit / diff
- exact command + env overrides
- seed 1337, token budget 2,999,910,400
- data SHA256 manifest check output
- GPU model/driver/torch/flash-attn/liger versions, GPU-hours
- final fixed CE, delta vs 3.0082439556717873, full benchmark JSON
- whether pilot/full run completed, any interruptions/replay
