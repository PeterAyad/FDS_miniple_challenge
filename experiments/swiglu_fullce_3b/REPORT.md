# SwiGLU + Full-Softmax Run Report

## Outcome

The run completed its scheduled 18,310 updates and exact 2,999,910,400-token endpoint. Final frozen L2 validation CE was **3.0103141739964485**, which is **0.002070218324661255 worse** than the supplied baseline target of `3.0082439556717873`; the target was not reached. This is a single-seed, public-development-set result.

This is **not a clean SwiGLU-vs-ReLU² architecture ablation**. The candidate used full-vocabulary softmax for every training update, while the supplied ReLU² baseline used sampled softmax during its stable phase and full softmax during decay. The run therefore changes both architecture and objective. Its early advantage over baseline cannot be attributed to SwiGLU, and the final small loss difference does not establish a general win or loss.

## Method and execution

- **Model:** random initialization, seed 1337; SwiGLU MLP, `d_model=640`, `d_ff=2048`, 18 layers; 146,496,016 trainable/total parameters. The supplied ReLU² control has the same parameter count and `d_ff=3072`.
- **Training:** 20 × 4 × 2,048 = 163,840 tokens/update; 18,310 scheduled updates. Muon LR `8e-4`, AdamW LR `6e-4`; BF16; full softmax on all updates; `torch.compile(mode="max-autotune-no-cudagraphs")`.
- **Data/schedule:** prepared `data-3b-v1` stream, seed/order/mixture and 1.5B L2 → 0.6B stable mixture → 0.9B cooldown schedule; data fingerprint `4a82930e7bf492ed1b3e01e7d20327c010858821fb4c4404cf19296fda34f16c`. Frozen tokenizer and validation hashes match the supplied artifacts.
- **Command:** `MODAL_APP_NAME=miniple-swiglu-fullce OUT_DIR=runs/swiglu_fullce_3b MLP_TYPE=swiglu D_FF=2048 SAMPLED_SOFTMAX=off modal run --detach modal_train.py`. The wrapper found `latest.pt` and resumed automatically.
- **Code:** training implementation in commit `76a2aba`; `b04f985` was a documentation-only commit during the resumed segment. The Modal trainer did not serialize its source SHA in run metadata.

The initial app (`ap-WHgolDMg32srRjq0SrY1Ac`) started training from step 0 on 2026-12-01 and was manually stopped after step 9,570. The resumed app (`ap-lnaQdQqyMAGSDMfwke0db1`) restored the step-9,000 checkpoint and completed at step 18,310 on 2026-12-02. Thus 570 updates, or **93,388,800 token exposures**, were replayed. The final scheduled endpoint remains 2,999,910,400 tokens, but total actual exposures including replay were **3,093,299,200**. The raw metrics retain duplicate validations at steps 9,250 and 9,500; comparisons below use one final value per step.

Training ran on one Modal NVIDIA A100-40GB allocation (8 CPU, 32 GiB RAM), PyTorch 2.8.0+cu128, FlashAttention 2.8.3.post1, and Liger 0.8.4. Trainer-process elapsed time across both segments was approximately **17,819 seconds (4.95 hours)**, excluding Modal startup/queueing and the overnight pause. This is not Track C timing evidence. The log reports peak VRAM around 19.24–19.25 GiB but does not distinguish allocated from reserved. The latest Modal billing summary was account-wide and cannot be attributed to this run.

## Results

| Configuration | Total/trainable parameters | Scheduled tokens | Actual exposures | Final fixed CE | Delta vs baseline | Target |
|---|---:|---:|---:|---:|---:|---|
| Supplied ReLU² control | 146,496,016 / 146,496,016 | 2,999,910,400 | 2,999,910,400 | 3.0082439556717873 | — | Met at final |
| SwiGLU + full softmax | 146,496,016 / 146,496,016 | 2,999,910,400 | 3,093,299,200 | 3.0103141739964485 | +0.002070218324661255 | Not reached |

At the preceding scheduled validation (step 18,250; 2,990,080,000 scheduled tokens), candidate CE was `3.010546885430813` versus baseline `3.0084694176912308` (delta `+0.002077467739582`). There was no scheduled candidate validation at or below the target. At step 1,000 the candidate was `0.08223` CE below baseline; by the last 23 unique validation points (step 13,000 through final), its mean delta was `+0.00034` CE. The early curve is especially confounded by the different training objective; this trajectory is not a causal architecture comparison.

Candidate perplexity at the final validation was `20.293774700094804` (baseline `20.251805613409555`). Evaluation used all 128 × 2,048 = 262,144 frozen validation targets, full vocabulary, batch size 20, CUDA BF16, FlashAttention, and Liger. Candidate validation SHA256: `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`; tokenizer SHA256: `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`.

The candidate's four zero-shot benchmark results were **not generated**. The post-run CE verification had one failed Modal app attempt (`ModuleNotFoundError: modal_train`) followed by a successful validation app; the successful output agrees with the run's saved `validation.json`. No held-out instructor test set was available.

## Interpretation and limitations

The exact scheduled endpoint is complete, but because the objective differed from the control this run does not answer whether SwiGLU alone improves equal-token quality. Under this combined configuration it narrowly missed the baseline's final CE, with one seed and a single public validation set. The result is not statistically conclusive and should not be generalized. The replay also increased actual training-token exposures beyond the nominal budget, which is disclosed rather than treated as an equal-compute run.

A follow-up intended to isolate architecture must hold the training objective, schedule, data order, seed, validation, and implementation constant between ReLU² and SwiGLU. The four zero-shot benchmarks should also be run before treating the experiment as a complete Track A submission.

## Artifacts

- `result.json`: machine-readable run summary.
- `raw/metrics.jsonl`: complete training/validation event stream, including both starts, replay, and final completion.
- `raw/SHA256SUMS`: checksums for the archived raw artifacts.
- `raw/train.log`, `raw/prepare.log`, `raw/status`: trainer and data-validation logs/status copied from the Modal volume.
- `raw/validation.json`: final full-vocabulary validation result.
- `raw/postrun-validation-failed.log`, `raw/postrun-validation-success.log`: post-run validation app attempts.
- Final checkpoint remains at `miniple-store:/runs/swiglu_fullce_3b/final_l3_mix.pt`; SHA256 `88fc332304a8277aa8f78e51b943ff416843d6fa2a8e74aca693a5e86b696e03`. It is not copied into Git.
- Baseline curve and environment evidence remain under `baselines/3b/`.
