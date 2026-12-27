# Experiment proposal

- Team / authors: Peter Ayad
- Primary track: **Track D (data mixture), objective A comparison (equal-token final CE)**
- One-sentence research question: Does training the 146.5M MiniPLE model on **L2 web text only** (dropping the L3 QA/style mixture entirely, using each L2 stream exactly once for 2,399,928,320 tokens) beat the default-mixture control at the same consumed-token count on the frozen validation CE?
- Hypothesis and mechanism: The default baseline spends 0.6B stable + 0.9B cooldown tokens on a 75/12.5/12.5 then 50/25/25 L2/QA/style mix. Removing QA/style frees 599,982,080 tokens of QA/style exposure; at equal *total* tokens the pure-L2 run instead reads ~0.6B more L2. The falsifiable claim is that L2-only at 2.4B tokens beats the default mixture at 2.4B tokens (control curve from `baselines/3b/metrics.jsonl`); it is refuted if final frozen CE is above the control's equal-token CE.
- Primary metric and exact success criterion: Mean full-vocabulary next-token CE over the first 128×2048 targets of `baselines/validation/val_l2.bin` (`scripts/evaluate_loss.py --batch-size 20`, BF16 CUDA), compared against the supplied baseline's validation curve at the same consumed tokens (step 14,500: 3.121347; step 14,750: 3.111336 at 2,375,680,000 / 2,416,640,000 tokens; our final is at 2,399,928,320). Secondary: zero-shot HellaSwag acc_norm, PIQA acc, ARC-Easy acc, ARC-Challenge acc_norm without `--limit`.
- Control and treatment (what changes, what is held fixed):
  - **Control:** supplied assignment 3B baseline (`baselines/3b/`, default mixture), used without retraining after all four training-stream SHA256s match `baselines/3b/data.sha256`; its published validation curve serves as the equal-token control.
  - **Treatment:** `--data-schedule l2_only` (branch `track-d-l2-only`): stage 1 reads `stage1_l2.bin` for 9,155 steps, cooldown reads `decay_l2.bin` for 5,493 steps; QA/style streams are never opened. Held fixed: model (146,496,016 params), Muon 8e-4 + AdamW 6e-4, WSD with 10M warmup, 163,840 tokens/update, sampled softmax pr360 with full softmax at decay, seed 1337, BF16, tokenizer/validation bytes, eval grid every 250 steps.
- Parameters: total / trainable / active / auxiliary / deployed: 146,496,016 / 146,496,016 / 146,496,016 / 0 / 146,496,016 (unchanged architecture). Expected peak VRAM ~19.25 GiB on RTX 3090 24 GB.
- Starting seed or checkpoint SHA256 and inherited training budget: random init, seed 1337, 0 inherited tokens.
- Data sources/revisions, tokenizer, splits, mixture, planned repeat exposure: prepared `data-3b-v1` corpus verified against `baselines/3b/data.sha256`; mixture = 100% L2 (stage1_l2.bin 1,499,955,200 tokens + decay_l2.bin 899,973,120 tokens); **zero repeated exposures, no stream wrapping**; tokenizer/validation frozen (`78025606…`, `cd9b0e5c…`).
- Training token budget, evaluation grid, learning-rate schedule: 2,399,928,320 predicted tokens (14,648 steps × 163,840), i.e. ~0.8× the 3B reference budget; validation every 250 steps (40,960,000 tokens) plus final step 14,648; WSD (62-step warmup inside stage 1, stable to step 9,155, linear decay to 0 over 5,493 steps).
- GPU model/allocation, estimated per-run and total GPU-hours: single NVIDIA RTX 3090 (24 GB) on vast.ai; estimated ~8–9 GPU-hours (baseline 3B run measured 38,104 s; this run drops 3,662 sampled-softmax steps).
- Pilot, correctness check, and ablation:
  - CPU: `python3 scripts/check_starter.py`, `python3 scripts/verify_artifacts.py --checkpoints none`, `python -m unittest discover -s tests -v` (includes `tests/test_l2_only_schedule.py`: schedule math, no-wrap required tokens, and a tiny end-to-end CPU run).
  - Bounded pilot: 24-step run (`STAGE1_TOKENS=2949120 DECAY_TOKENS=983040 DATA_SCHEDULE=l2_only`) checking finite loss, stage labels `stable-L2`/`decay-L2`, checkpoints, and no crash before the full run.
  - Ablation logic: vs the default-mixture control at equal tokens, this isolates "remove QA/style"; combined with `origin/track-d` (l3_early_l2_cooldown, CE 2.98907 at 3B) it brackets the value of L3 data.
- Stopping conditions and target-checkpoint saving: stop only on OOM/NaN; save `latest.pt` every 1,000 steps, `stage1_end.pt` at step 9,155, and the exact-budget `final_l2_only.pt` at step 14,648.
- Final evaluation / untouched test plan: `scripts/evaluate_loss.py --batch-size 20` on `baselines/validation` plus `scripts/evaluate.py` (all four benchmarks, no `--limit`) on `final_l2_only.pt`; plot with `loss_plots.py`.
- Primary references and code revisions: MiniPLE starter `99aa2da` (main); branch `track-d-l2-only` commit implementing `--data-schedule l2_only`.
- Known risks or uncertainties: single seed 1337; at 2.4B tokens the absolute CE is expected to be worse than the 3B target 3.0082439556717873 — the comparison is strictly equal-token against the control curve; full-softmax cooldown throughput on this host must be confirmed in the pilot.

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| control | default mixture (supplied `baselines/3b`, not retrained) | 1337 | 2,999,910,400 | 10.6 (reference) | CE 3.0082439556717873 @3B; 3.121347 @2.376B | compare at equal tokens |
| pilot | l2_only, 24 steps | 1337 | 3,932,160 | ~0.1 | PASS (finite loss, stable-L2/decay-L2 labels, full softmax in decay) | launch full run |
| candidate | l2_only full run | 1337 | 2,399,928,320 | 6.0 | CE 3.0148038640618324 @2.4B (control ≈3.115 at equal tokens; benchmarks in evaluation.json) | beats default mixture at equal tokens; done |
