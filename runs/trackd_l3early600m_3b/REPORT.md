# Track D dose-response — `l3_early_600m_l2_cooldown` (data-order only), objective A

## Question and claim

**Track D, objective A, single authorized dose-response run.** Does moving the L3
QA/style window even earlier — from step 5,493 (≈900M tokens, the winning
`l3_early_l2_cooldown` run) to step 3,662 (2/7 of the stable stage, 599,992,320 tokens) —
lower the fixed full-vocabulary validation CE further at the identical 2,999,910,400-token budget?

**Pre-registered thresholds** (ledger, written before launch): beat 2.9890720024704933 →
dose-response trend; within ±0.005 → saturation.

**Outcome:** final fixed CE (batch-20 BF16 frozen evaluator) **2.9864973425865173** →
**TREND** (beats the W=5493 candidate by **−0.00257**, beats the control by **−0.02175**).
Margin is small and single-seed; see Interpretation.

## Method

One changed factor vs `runs/trackd_l3early_3b`: L3 window start W = (2·stage1_steps)//7 = 3,662
instead of 5,493. Same window (7,324 steps, 50/25/25 `(l2,l2,qa,style)`), same new pure-L2 tail
[10,986, 12,817) (1,831 steps) before the pure-L2 cooldown [12,817, 18,310). Same prepared
files, per-file token totals, LR/loss schedule, seed 1337, model/optimizer/validation.

| Phase | Steps | Tokens | Source |
|---|---:|---:|---|
| A: pure L2 | [0, 3662) | 599,992,320 | `stage1_l2.bin` |
| B: L3 mix window | [3662, 10986) | 1,200,012,800 | `(l2,l2,qa,style)`, L2 from `stage1_l2.bin` continuing |
| B2: pure L2 tail | [10986, 12817) | 299,901,440 | `stage1_l2.bin` continuing |
| C: pure L2 cooldown | [12817, 18310) | 900,003,840 | `decay_l2.bin` |

Per-file microbatch totals asserted equal to baseline: stage1_l2 36,620 / decay_l2 21,972 /
qa 7,324 / style 7,324 (verified in-run via `source_tokens_seen`: 1,499,955,200 / 899,973,120 /
299,991,040 / 299,991,040).

Code: branch `track-d-l3early600m`, commit `42c1179` (+ test-fix commits); schedule logic in
`train.py` (`L3_EARLY_SCHEDULES`, generalized window with `l3_window_end_step` / `l2_tail_steps`);
tests 57/57 OK, `check_starter` PASS, data SHA256 all OK, `validate-data-only` PASS.

## Results

| Configuration | Total params | Consumed tokens | Fixed CE (batch-20 BF16) | Δ vs control 3.0082439556717873 | GPU-hours | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Control (supplied baseline) | 146,496,016 | 2,999,910,400 | 3.0082439556717873 | — | (supplied) | not verified |
| `l3_early_l2_cooldown` (W=5493) | 146,496,016 | 2,999,910,400 | 2.9890720024704933 | −0.01917 | 10.22 | 19.16 GiB |
| **`l3_early_600m_l2_cooldown` (W=3662)** | 146,496,016 | 2,999,910,400 | **2.9864973425865173** | **−0.02175** | 10.34 | 19.25 GiB |

Benchmarks (×100, batch 8, bf16; pre-specified metrics only):

| Task | Metric | 600m candidate | W=5493 candidate | Baseline | Δ vs W=5493 |
|---|---:|---:|---:|---:|---:|
| HellaSwag | acc_norm | 33.21 | 33.00 | 32.60 | +0.21 |
| PIQA | acc | 64.58 | 64.15 | 64.85 | +0.43 |
| ARC-Easy | acc | 54.21 | 54.38 | 54.63 | −0.17 |
| ARC-Challenge | acc_norm | 26.96 | 27.47 | 26.37 | −0.51 |

All deltas within ~1 pooled standard error of both references — no detectable downstream change.

## Interpretation

- The dose-response point supports a **trend**: W=3662 (2.9865) < W=5493 (2.9891) < baseline
  (3.0082) at equal tokens. The W-step (−0.0026) is smaller than the control gap (−0.019),
  and both candidate runs are single-seed, so run-to-run noise is unmeasured; the trend claim
  is directional, not a measured slope.
- The known **distribution-matching confound** applies to both candidates: validation is pure L2
  and both end on pure L2 cooldown. The comparison isolates *onset timing* only because the
  cooldown is identical across candidates.
- No mechanism ablation (e.g. L3-only-in-cooldown mirror) was run; no causal claim beyond ordering.

## Cost and limitations

- GPU-hours: **10.34** (1× RTX 3090, instance 65916210, Quebec, driver 610.57.04, torch 2.8.0+cu128,
  flash-attn 2.8.3.post1). Wall time 2026-12-14 23:49:47 → 2026-12-15 10:10:02 UTC.
- Cooldown full-softmax ~75.5k tok/s (guard ≥30k OK). Pilot (24 steps) PASSED before the full run.
- Single seed (1337); no held-out test set; validation-only development signal.
- Data download from this host needed curl pre-fetch (script's urlopen read timed out); parts
  verified by SHA256 before install.

## Artifacts

- This directory: `metrics.jsonl`, `train.log`, `validation.json` (CE 2.9864973425865173),
  `evaluation.json`, `track_d_plot.png`, `track_d_curve.csv`, `status`=complete.
- Checkpoint on instance 65916210: `runs/trackd_l3early600m_3b/final_l3_mix.pt`,
  sha256 `54c3cf87b331061dec8da085622ceed7ce58bfb6907b885010d975f1d0e371ff`.
- Control: `baselines/3b` (supplied; not retrained). Ledger: `runs/ledger_track_d.md`.
