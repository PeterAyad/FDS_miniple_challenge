# Track D — `l3_early_l2_cooldown` (data-order only), objective A

## Question and claim

**Track D, objective A.** Starting condition: random init (scratch). Question: does reordering the same token streams — moving the L3 QA/style mix earlier and finishing on pure L2 — improve the fixed full-vocabulary next-token validation CE at the identical 2,999,910,400-token budget?

**Hypothesis:** The model gets L3 instruction/style exposure while the learning rate is still high, then consolidates on core L2 during a pure-L2 cooldown, yielding equal- or lower-final CE.

**Pre-registered thresholds** (written before launch, 2026-12-06 17:41 UTC): success final CE ≤ 2.998; inconclusive within ±0.01 of control 3.0082439556717873; refuted > 3.018.

**Outcome:** final fixed CE **2.9890720024704933**, delta **−0.01917**, → **SUCCESS**.

## Method

One changed variable: **data order only**. Same prepared source files, same per-file token consumption, same LR/sampled-softmax schedule, same seed 1337, same model/optimizer/loss/validation protocol. Only the within-run order of source files changed.

Phase table (real 3B config, 18,310 steps, 163,840 tokens/step):

| Phase | Baseline | Variant (`l3_early_l2_cooldown`) |
|---|---|---|
| A | `[0,9155)` 100% L2 `stage1_l2.bin` | `[0,5493)` 100% L2 `stage1_l2.bin` |
| B | `[9155,12817)` pattern `(l2,l2,l2,qa,l2,l2,l2,style)`, L2 from `decay_l2.bin` | `[5493,12817)` pattern `(l2,l2,qa,style)`, L2 from `stage1_l2.bin` (continuing) |
| C | `[12817,18310)` pattern `(l2,l2,qa,style)`, L2 from `decay_l2.bin` | `[12817,18310)` 100% L2 `decay_l2.bin` |

Variant effective data-mix boundary W = 5493 (window 7324 steps). Per-file microbatch totals (equal to baseline): stage1_l2 = 36,620; decay_l2 = 21,972; qa = 7,324; style = 7,324 (40960 tokens/microbatch → 1,499,955,200 / 899,973,120 / 299,991,040 / 299,991,040 tokens).

Code changes (commit `e80c2dd`, `git diff --stat main..HEAD`):

```
 .gitignore                     |   2 +
 docs/SETUP.md                  |   2 +-
 docs/TRACK_D_RUN.md            | 135 +++++++++
 loss_plots.py                  |  14 +-
 scripts/check_starter.py       |   1 +
 scripts/plot_track_d.py        | 115 ++++++++
 scripts/print_data_schedule.py | 122 ++++++++
 scripts/train.sh               |   2 +
 tests/test_data_schedule.py    | 617 +++++++++++++++++++++++++++++
 train.py                       | 576 +++++++++++++++++++++++++-----
 10 files changed, 1517 insertions(+), 69 deletions(-)
```

## Control validity

Baseline `baselines/3b` used as the supplied control **without retraining** (allowed for A/B after parity checks). Parity evidence:
- Training-stream SHA256 matched `baselines/3b/data.sha256` (stage1_l2, decay_l2, decay_l3_qa, decay_l3_style, tokenizer, val_l2 all OK).
- Phase-A validation CE matched baseline (max abs diff **0.0023276** at step 1250, over steps 250–5250).
- `source_tokens_seen` exact: 1,499,955,200 / 899,973,120 / 299,991,040 / 299,991,040; total tokens 2,999,910,400.
- Trainer final CE == evaluator CE (diff 0.0).

Hardware/software differences vs the supplied baseline run (disclosed):

| | Candidate | Baseline (supplied) |
|---|---|---|
| GPU | RTX 3090 (Vast, 24GB) | RTX 3090 (24GB) |
| Driver | 580.126.09 | 580.105.08 |
| CUDA | 12.8 | 12.8 (driver reports 13.0) |
| torch | 2.8.0+cu128 | 2.8.0+cu128 |
| flash-attn | 2.8.3.post1 | 2.8.3.post1 |
| liger-kernel | 0.8.4 | 0.8.4 |
| numpy | 2.5.5 | 2.5.3 |
| Python | 3.12.16 | 3.12.3 |
| tokenizers | 0.23.3 | 0.23.2 |

Baseline peak VRAM / power / clock / cache policy: not verified beyond what is in `baselines/3b/hardware.json` and `timing.json` (read; see Artifact index).

## Results

| Configuration | Total params | Consumed tokens | Fixed CE | Target reached? | GPU-hours | Peak VRAM |
|---|---:|---:|---:|---|---:|---:|
| Control (supplied) | 146,496,016 | 2,999,910,400 | 3.0082439556717873 | reference | (supplied run) | not verified |
| Candidate | 146,496,016 | 2,999,910,400 | **2.9890720024704933** | **yes (≤2.998)** | 10.22 | 19.16 GiB |

Benchmarks (exact metric keys; values ×100, stderr ×100; n in parens). Only the four metrics pre-specified:

| Task | Metric | Candidate | stderr | Baseline | stderr | Δ |
|---|---:|---:|---:|---:|---:|---:|
| HellaSwag | acc_norm | 33.00 | 0.469 | 32.60 | 0.468 | +0.40 |
| PIQA | acc | 64.15 | 1.119 | 64.85 | 1.114 | −0.71 |
| ARC-Easy | acc | 54.38 | 1.022 | 54.63 | 1.022 | −0.25 |
| ARC-Challenge | acc_norm | 27.47 | 1.304 | 26.37 | 1.288 | +1.11 |

Every Δ is within about one pooled standard error of the baseline (|Δ|/pooled_se: HellaSwag 0.60, PIQA 0.45, ARC-Easy 0.17, ARC-Challenge 0.61), i.e. **no detectable downstream change**. This is not claimed as a trade-off or a gain.

## Plots

![CE vs tokens](track_d_plot.png)

Underlying data: `track_d_curve.csv` (candidate and baseline validation CE vs tokens; boundaries marked).

From the CSV (nearest validation points): CE difference (candidate − baseline) at the end of phase A (≈step 5500, nearest logged) = **+0.0125**; at the end of the mix window (≈step 12750, nearest logged) = **+0.0162**; at the final step 18310 = **−0.0192**. So the candidate is *above* baseline throughout phases A and B and only drops *below* baseline after the cooldown begins — the CE gap is consistent with appearing only after cooldown starts.

## Interpretation

- The variant's final-CE improvement is small relative to run-to-run noise and is unmeasured (single seed).
- The CE gain may be partly or wholly **distribution matching**: validation is pure L2 and the variant ends on pure L2, so the final CE compares a model conditioned on pure L2 more heavily against a pure-L2 validation set.
- No mechanism ablation was run (budget), so no causal explanation is claimed.

## Cost and limitations

- GPU-hours: **10.22** (1× RTX 3090). Run cost ≈ **$2.40**; total Vast spend **$3.86** (includes two stuck instances ~$0.09 and setup/download).
- Preparation/download time not included in training time.
- Development holdout only (public validation); no held-out test set.
- Single seed; run-to-run noise unmeasured → preliminary.
- Different hardware/software (driver/GPU host) from the supplied baseline run.
- Timing is not a speed claim.

Failures: (1) two stuck Vast instances (`64412306`, `64417047`) destroyed after image pull failed; (2) an earlier analysis mislabeled ARC-Easy acc_norm as acc (corrected in ledger); (3) pilot's full-softmax cooldown tok/s (~4,995) was unrepresentative of the full run.

## Next experiments (proposed, not done)

1. A second seed of the same variant (seed 1338/1339) to measure run-to-run noise.
2. The mirror variant (L3 only in the cooldown) as the mechanism ablation that isolates the timing effect.

## Artifact index and references

- `result.json`, `REPORT.md`, `REPRODUCE.md`, `track_d.patch`, `track_d_plot.png`, `track_d_curve.csv` (this directory).
- `metrics.jsonl`, `train.log`, `validation.json`, `evaluation.json`, `environment.txt`, `final_l3_mix.pt` (sha256 `1f395762aaaee69a370785cc9d8b1ef501c3cf02ca1453f341d2a48b63f82446`).
- Ledger: `runs/ledger_track_d.md`.
- Control: `baselines/3b` (supplied; not a run performed here).
- Code: commit `e80c2dd662e0921627cbd46da7ae5254cda32a6a` (branch `track-d`).
- Data: Ultra-FineWeb `02c85641e3d19a854be2e09139c25adaa9518063`; Ultra-FineWeb-L3 `bc3b1ba986fcaef6871b9790a413b16267c2de0f` (see `docs/DATA_ATTRIBUTION.md`).
