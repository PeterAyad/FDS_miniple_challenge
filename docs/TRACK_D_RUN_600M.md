# Track D dose-response run: `l3_early_600m_l2_cooldown` (data-order only)

This is the **one remaining full run**. It extends the winning `l3_early_l2_cooldown`
variant (final CE 2.9890720024704933 vs control 3.0082439556717873) along the only
direction that showed a gain: **earlier L3 exposure at high learning rate**.

## Hypothesis (falsifiable, pre-registered)

Moving the L3 QA/style window from step 5,493 (≈900M tokens) to step 3,662
(≈600M tokens, 2/7 of the stable stage) — while keeping per-file token totals,
seed 1337, the pure-L2 tail, and the pure-L2 cooldown unchanged — tests whether the
early-L3 benefit is a dose-response trend or already saturated at 5,493.

- If final CE < 2.9890720024704933: evidence of a trend (earlier L3 helps further).
- If final CE ≈ 2.989 ± 0.005: evidence of saturation at the 5,493 onset.
- Either outcome upgrades the report; both are interpreted against the known
  distribution-matching confound (validation is pure L2; cooldown is pure L2).

## Changed variable (one factor)

`--data-schedule l3_early_600m_l2_cooldown` (or `DATA_SCHEDULE=l3_early_600m_l2_cooldown`).
Everything else identical to `runs/trackd_l3early_3b`: same prepared files, same per-file
token consumption, same LR/loss schedule, same seed 1337, same model/optimizer/validation,
same effective batch 163,840 tokens/step.

## Phase table (real 3B config: 18,310 steps, 163,840 tok/step)

| Phase | Step range (0-based) | Source order | L2 source file |
|---|---|---|---|
| A: L2 only | [0, 3662) = [0, 599,992,320 tok) | 100% L2 | `stage1_l2.bin` |
| B: L3 early mix window | [3662, 10986) = [599,992,320, 1,800,005,120 tok) | `(l2,l2,qa,style)` repeating (50/25/25) | L2 slots from `stage1_l2.bin` continuing |
| B2: pure L2 tail | [10986, 12817) = [1,800,005,120, 2,099,906,560 tok) | 100% L2 | `stage1_l2.bin` continuing |
| C: pure L2 cooldown | [12817, 18310) = [2,099,906,560, 2,999,910,400 tok) | 100% L2 | `decay_l2.bin` |

Window computation: `W = (2 * stage1_steps) // 7` = 3662; `window_steps` = 7324 (fixed by
per-file token parity); `window_end` = 10986; `tail` = 1831 steps. Per-file microbatch totals
are asserted equal to baseline by `build_data_schedule_plan()` and checked in tests:
`stage1_l2` 36,620 / `decay_l2` 21,972 / `qa` 7,324 / `style` 7,324.

## CPU dry-run (no model/GPU/data reads)

```bash
python3 scripts/print_data_schedule.py --data-schedule l3_early_600m_l2_cooldown --compare-baseline
python3 train.py --data-dir data/ultrafineweb_3b --data-schedule l3_early_600m_l2_cooldown --print-data-schedule
python -m unittest discover -s tests -v   # includes 600m parity/boundary tests
```

## Pilot (GPU, tiny budget; must pass before any full run)

```bash
GPU_ID=0 OUT_DIR=runs/trackd_l3early600m_pilot \
  DATA_SCHEDULE=l3_early_600m_l2_cooldown \
  STAGE1_TOKENS=2949120 DECAY_TOKENS=983040 MIX_START_TOKENS=2293760 WARMUP_TOKENS=327680 \
  bash scripts/train.sh
```

Pilot geometry: 18 stable + 6 decay = 24 steps; W = 2*18//7 = 5, window 4 steps,
window_end 9, tail 9 steps. Pass criteria: all four phases observed in the log
(`L2_early` → `l3_mix_early` → `L2_tail` → `L2_cooldown`), `mix_start.pt` at step 5,
`stage1_end.pt` at step 18, finite full-vocab validation CE at step 24, cooldown
full-softmax tok/s sane, `source_tokens_seen` totals exact.

## Full run (ONLY after explicit approval)

```bash
GPU_ID=0 OUT_DIR=runs/trackd_l3early600m_3b DATA_SCHEDULE=l3_early_600m_l2_cooldown bash scripts/train.sh
```

Pre-registered thresholds vs candidate 2.9890720024704933 (batch-20 BF16 frozen evaluator):
beat it → trend; within ±0.005 → saturation; cooldown tok/s guard ≥ 30k after ~step 12900.

## Post-run evaluation / plotting

Same commands as `docs/TRACK_D_RUN.md` with `runs/trackd_l3early600m_3b` as the run dir
(evaluate_loss.py batch 20, evaluate.py batch 8, plot_track_d.py — which now also draws
the window-end boundary for this schedule).
