# Experiment proposal

- Team / authors: Peter Ayad
- Primary track (A/B/C/D/E/F; specify D objective or F starting condition): **Track A — Quality at equal tokens**
- One-sentence research question: Does replacing the 146.5M MiniPLE model's `ReLU²` FFN (`d_ff=3072`) with a parameter-matched `SwiGLU` gated FFN (`d_ff=2048`) achieve a lower full-vocabulary next-token validation cross-entropy at 2,999,910,400 predicted tokens?
- Hypothesis and mechanism: Replacing `fc2(relu(fc1(norm(x)))²)` with `fc2(silu(gate_proj(norm(x))) * up_proj(norm(x)))` introduces multiplicative input-dependent gating that improves representational expressiveness per FFN parameter while keeping both total parameter count (146,496,016) and FFN FLOPs unchanged (`3 × 640 × 2048 == 2 × 640 × 3072`). The hypothesis is falsified if final frozen validation CE is ≥ `3.0082439556717873` (or within run-to-run noise).
- Primary metric and exact success criterion: Mean full-vocabulary ordinary next-token cross-entropy in nats over the first `128 × 2048 = 262,144` targets of `baselines/validation/val_l2.bin` (`scripts/evaluate_loss.py --batch-size 20`, BF16 CUDA) strictly below `3.0082439556717873`, with secondary zero-shot benchmark reporting (HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm`).
- Control and treatment (what changes, what is held fixed):
  - **Control:** Unchanged supplied assignment 3B baseline (`baselines/3b/`, `ReLU2MLP`, `d_ff=3072`, commit `ab78ea34b49edc000e8dc05128857ce6b036c721`), subject to canonical data SHA256 verification (`baselines/3b/data.sha256`).
  - **Treatment:** `SwiGLUMLP` (`mlp_type="swiglu"`, `d_ff=2048`, selectable with `--mlp-type swiglu --d-ff 2048`) in `model.py`. Held fixed: `d_model=640`, `n_layers=18`, GQA (`8` query / `2` KV heads, `head_dim=64`), attention pattern `GGLLLGLLLGLLLGLLLG`, local RoPE window `256`, global NoPE, attention sinks (`144`), PLE (`ple_dim=64`), tied embeddings, Muon (`8e-4`) + AdamW (`6e-4`), WSD schedule, `163,840` tokens/update (`20 × 2048 × 4`), sampled softmax (`pr360`, full at decay), seed `1337`, and exact 3B data stream/order.
- Parameters: total / trainable / active / auxiliary; expected peak VRAM:
  - Total / trainable / active / deployed: `146,496,016` / `146,496,016` / `146,496,016` / `146,496,016` (`+0` parameters vs baseline).
  - Auxiliary: `0` (no auxiliary heads added).
  - Expected peak VRAM: ~`19.25 GiB` (matching baseline `train.log` on RTX 3090 24 GB).
- Starting seed or checkpoint SHA256 and inherited training budget: Random initialization with seed `1337`; `0` inherited training tokens.
- Data sources/revisions, tokenizer, splits, mixture, planned repeat exposure: Prepared 3B corpus (`data/ultrafineweb_3b/`, release `data-3b-v1`), verified against `baselines/3b/data.sha256`. Frozen `tokenizer.json` (`78025606...`) and `val_l2.bin` (`cd9b0e5c...`). Curriculum: `1.5B` L2-only (`stage1_l2.bin`), `0.6B` stable `75/12.5/12.5` L2/QA/style, `0.9B` cooldown `50/25/25` L2/QA/style; no repeated exposures.
- Training token budget, evaluation grid, learning-rate schedule: Exact `2,999,910,400` predicted tokens (`18,310` steps of `163,840` tokens); validation every `250` steps (`40,960,000` tokens) plus final step `18,310`; WSD schedule (`10M` warmup = `62` steps inside stage 1, stage 1 = `12,817` steps total including `12,755` stable steps, `0.9B` linear decay = `5,493` steps; total `18,310` steps).
- GPU model/allocation, estimated per-run and total GPU-hours: Single NVIDIA RTX 3090 (24 GB); estimated ~`10.6` GPU-hours per full 3B run (baseline measured `38,104 s`).
- Pilot, correctness check, and ablation:
  - CPU correctness checks: `python3 scripts/check_starter.py`, `python3 scripts/verify_artifacts.py --checkpoints none`, `python -m unittest discover -s tests -v` (including `tests/test_swiglu_model.py` verifying parameter parity, legacy baseline-checkpoint compatibility, causality, gradient flow, and `MuonAdamW` grouping).
  - Bounded pilot inside the full run: use the scheduled validation curve at steps `250`–`2,000` (0.04B–0.33B tokens) as the pilot. Compare against the supplied baseline curve (`5.4370` at `250`, `4.4070` at `500`, `3.8724` at `1,000`, `3.5943` at `2,000`). Abort only on OOM, NaN/Inf, or a clearly worse loss (> `0.10` CE above baseline at both `1,000` and `2,000`); otherwise continue the exact 3B run. This avoids a separate pilot data/schedule setup.
  - Ablation: the supplied `baselines/3b` ReLU² (`d_ff=3072`) run is the matched control. The same source now supports a local matched ReLU² rerun if software parity is questioned: `MLP_TYPE=relu2 D_FF=3072 GPU_ID=0 OUT_DIR=runs/relu2_3b bash scripts/train.sh`.
- Stopping conditions and target-checkpoint saving: Stop only on OOM, NaN/Inf loss, or the early-gate condition above. Save periodic recovery checkpoints (`--save-interval 1000` -> `latest.pt`), the first validation checkpoint at or below `3.0082439556717873` (`target_reached.pt`, for optional Track B evidence), the data-mixture and stage-1 branch checkpoints, and the exact-budget `final_l3_mix.pt` at step `18,310`.
- Final evaluation / untouched test plan: Evaluate `runs/swiglu_3b/final_l3_mix.pt` with `scripts/evaluate_loss.py --batch-size 20` on `baselines/validation` and `scripts/evaluate.py` across all four zero-shot benchmarks (HellaSwag, PIQA, ARC-Easy, ARC-Challenge) without `--limit`, and plot curves with `loss_plots.py`.
- Primary references and code revisions: Shazeer (2020), *GLU Variants Improve Transformer* (https://arxiv.org/abs/2002.05202); MiniPLE starter baseline (`ab78ea34b49edc000e8dc05128857ce6b036c721`).
- Known risks or uncertainties: Single-seed variance at 3B scale; `SwiGLUMLP` adds one extra linear projection per layer (`gate_proj`, `up_proj`, `fc2`), which could slightly affect kernel fusion or Muon Newton-Schulz bucket count compared to `ReLU2MLP`. The expected peak-VRAM and equal-throughput figures are estimates and must be confirmed by the first logging interval.

## Execution outcome (2026-12-02)

The completed run did **not** follow the proposal's planned sampled-softmax objective: `SAMPLED_SOFTMAX=off` used full-vocabulary softmax for every training update. This changes both the FFN architecture and the training objective relative to the supplied baseline, which uses sampled softmax during its stable phase and full softmax during decay. Treat this as a combined experiment, not evidence isolating the SwiGLU architecture.

- Command: `MODAL_APP_NAME=miniple-swiglu-fullce OUT_DIR=runs/swiglu_fullce_3b MLP_TYPE=swiglu D_FF=2048 SAMPLED_SOFTMAX=off modal run --detach modal_train.py`
- The first app stopped at step 9,570. The resumed app restored `latest.pt` at step 9,000 and completed step 18,310; 570 updates (93,388,800 token exposures) were replayed. The final scheduled budget was 2,999,910,400 tokens; total exposures including replay were 3,093,299,200.
- Final frozen validation: CE `3.0103141739964485`, perplexity `20.293774700094804`; baseline CE `3.0082439556717873`; delta `+0.002070218324661255`. The target was not reached. No candidate zero-shot benchmark evaluation was produced.
- Full report, machine-readable result, raw metrics, logs, and evaluation output: [`experiments/swiglu_fullce_3b/`](experiments/swiglu_fullce_3b/).

## Reproduction

- Environment and parity:
  - `bash scripts/install.sh`
  - `source .venv/bin/activate`
  - `python -m unittest discover -s tests -v`
  - `python scripts/check_starter.py`
  - `python scripts/verify_artifacts.py --checkpoints none`
  - `python scripts/download_data.py`
  - `python train.py --data-dir data/ultrafineweb_3b --validate-data-only`
  - `(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)`
- Candidate 3B run (defaults are SwiGLU / `d_ff=2048`; the explicit flags make the revision self-documenting):
  - `MLP_TYPE=swiglu D_FF=2048 GPU_ID=0 OUT_DIR=runs/swiglu_3b bash scripts/train.sh`
- Matched ReLU² ablation/control rerun (optional, only if needed for local software parity):
  - `MLP_TYPE=relu2 D_FF=3072 GPU_ID=0 OUT_DIR=runs/relu2_3b bash scripts/train.sh`
- Final evaluation:
  - `python scripts/evaluate_loss.py --checkpoint runs/swiglu_3b/final_l3_mix.pt --data-dir baselines/validation --batch-size 20 --out runs/swiglu_3b/validation.json`
  - `python scripts/evaluate.py --checkpoint runs/swiglu_3b/final_l3_mix.pt --data-dir data/ultrafineweb_3b --out runs/swiglu_3b/evaluation.json`
  - `python loss_plots.py runs/swiglu_3b`

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| control (`baselines/3b`) | Supplied ReLU² (`d_ff=3072`) baseline | 1337 | 2,999,910,400 | 10.58 | CE `3.008244` (supplied) | Compare against candidate |
| candidate (`runs/swiglu_fullce_3b`) | SwiGLU (`d_ff=2048`) plus full-softmax objective throughout | 1337 | 2,999,910,400 scheduled; 3,093,299,200 exposures including replay | 4.95 trainer-process hours; GPU allocation time not separately attributed | Final CE `3.010314`; target missed; combined/confounded result | Run matched-objective comparison before attributing effects |
| ablation | Matched ReLU² (`MLP_TYPE=relu2 D_FF=3072`) on identical env if software/hardware differs | 1337 | 2,999,910,400 | ~10.6 est. | Optional / pending budget | Run if needed for strict parity |
