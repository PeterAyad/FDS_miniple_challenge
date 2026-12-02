# MiniPLE Project Memory & Agent Instructions

This file is the single source of truth for the MiniPLE challenge work in this repo. It replaces the need for `../changes_test.md` and `../MiniPLE_Challenge.pdf` for day-to-day work. Read this before editing, launching, or reporting results.

## 0) Current State (supersedes stale run notes below)

- **Branch**: `exp/swiglu-fullce`, based on `main`; latest commit `b04f985`. The training implementation is from `76a2aba`; `b04f985` only updates this instruction file.
- **Latest experiment**: completed full-vocabulary SwiGLU run in Modal volume `miniple-store:/runs/swiglu_fullce_3b/`; report and downloaded raw evidence are under `experiments/swiglu_fullce_3b/`.
- **Result**: step 18,310 final CE `3.0103141739964485`, perplexity `20.293774700094804`, versus baseline target `3.0082439556717873` (delta `+0.0020702183`; target not reached). This is a **combined/confounded experiment**: SwiGLU architecture plus full-softmax training at every step, unlike the supplied baseline's sampled-softmax stable phase. It is not a clean architecture-only Track A result.
- **Budget and replay**: final scheduled endpoint was exactly 18,310 steps / 2,999,910,400 tokens. The first app reached step 9,570, then resumed from the step-9,000 checkpoint, replaying 570 updates (93,388,800 additional token exposures); total exposures including replay were 3,093,299,200. The curve has duplicate validation records at steps 9,250 and 9,500 due to this replay; preserve raw logs and deduplicate by step for comparisons.
- **Apps**: training app `ap-WHgolDMg32srRjq0SrY1Ac` stopped manually on 2026-12-01; resume app `ap-lnaQdQqyMAGSDMfwke0db1` completed on 2026-12-02. Post-run validation app `ap-rJdWL8FqtCX1bFp198k5Gf` failed to import `modal_train`; follow-up app `ap-LbXArUjOjkPsRV74bB9bI7` completed validation successfully. These apps are stopped.
- **Environment**: one NVIDIA A100-40GB, 8 CPU, 32 GiB RAM; BF16, PyTorch 2.8.0+cu128, FlashAttention 2.8.3.post1, Liger 0.8.4. Trainer-process elapsed time across both segments was about 4.95 hours; this is not Track C timing evidence. The latest account-level Modal billing summary is not attributable to this run alone.
- **Final artifacts**: checkpoint SHA256 `88fc332304a8277aa8f78e51b943ff416843d6fa2a8e74aca693a5e86b696e03`; the checkpoint remains on the Modal volume. Candidate zero-shot benchmark results were not generated. Sections 5-11 retain implementation notes and historical context; use the experiment report for the latest verified status.

## 1) Project Identity

- **Project**: MiniPLE Challenge - small language models, controlled experiments. Upstream: `https://github.com/spindro/miniple-challenge`.
- **Nested repo / working dir**: `/mnt/Data/Shared/Master's/FDS/FDS Project/miniple-challenge`
- **Workspace root**: `/mnt/Data/Shared/Master's`
- **Git state (current)**: branch `exp/swiglu-fullce` based on `main`; previous `solution_peter` branch deleted. SwiGLU/objective/runner changes are re-applied in the working tree and uncommitted; `modal_train.py` is untracked.
- **Key files**: `README.md`, `docs/PROTOCOL.md`, `docs/TRACKS.md`, `docs/SETUP.md`, `docs/DISTRIBUTION.md`, `PROPOSAL.md`, `train.py`, `model.py`, `sampled_softmax.py`, `muon.py`, `scripts/train.sh`, `scripts/check_starter.py`, `scripts/verify_artifacts.py`, `scripts/download_data.py`, `scripts/evaluate_loss.py`, `scripts/evaluate.py`, `loss_plots.py`, `tests/test_swiglu_model.py`, `modal_train.py`, `templates/*`, `baselines/`.

## 2) Track We Are Following (and Why)

**Research objective: Track A - Quality at equal scheduled token budget.**

- **Goal**: beat the unchanged 3B ReLU² baseline on final full-vocabulary next-token cross-entropy, at the exact same token budget.
- **Target**: final validation CE **strictly below `3.0082439556717873`** (baseline `baselines/3b/validation.json`, step 18,310, 2,999,910,400 tokens).
- **Latest evidence label**: the completed SwiGLU run is a combined architecture/objective experiment because it used full softmax throughout, unlike the baseline's sampled-softmax stable phase. Its equal-scheduled-token endpoint is useful Track A evidence for that combined recipe, but it is not a clean one-factor architecture ablation.
- **Success criterion**: lower final CE at the exact endpoint, not fewer tokens or faster wall-clock. The latest candidate missed the baseline target; see `experiments/swiglu_fullce_3b/REPORT.md`.
- **Why not Track B as primary**: `target_reached.pt` (first CE <= baseline target) is useful secondary token-efficiency evidence, but Track A requires the final CE at the exact 18,310-step budget. A crossing before final is not a Track A win by itself.
- **Why not Track C**: Track C requires RTX 3090 or matched hardware and matched timing policy. Our full runs were on Modal **A100-40GB** (different hardware/software/cache/timer boundary). A100 timings are not Track C evidence.
- **Why not Track D/E/F**: no data-mixture change (Track D), no pretrained-weight fine-tuning stage (Track E), no Italian adaptation (Track F). A-D start from random weights.

## 3) Hard Protocol Constraints (Non-Negotiable)

- **A-D random init**: start from random weights. Never disguise pretrained initialization as scratch training.
- **Exact reference budget**: `2,999,910,400` predicted tokens; `18,310` steps; `163,840` tokens/step (`20 * 4 * 2048`); seed `1337`.
- **Frozen validation**: `baselines/3b/val_l2.bin`, 128 sequences × 2048 tokens, full-vocabulary next-token CE. Do not alter validation bytes, tokenizer, causal context, target alignment, loss normalization, task prompts, or benchmark examples.
- **Comparable size**: Track A/B/C comparable range 131.85M-161.15M total params; count all params/experts/tables/heads honestly. Our SwiGLU config is exact parity: **146,496,016** params.
- **Training loss != validation CE**: training uses sampled-softmax in stable phase and full softmax in decay (`--full-softmax-at-decay`); validation is always full-vocabulary CE. Never compare sampled training loss to validation CE or across regimes.
- **Data fixed for Track A**: same prepared corpus `data-3b-v1`, same order/mixture, same tokenizer/validation hashes. Do not change mixture, source order, or seed to improve score.
- **Baselines immutable**: never edit `baselines/`. Adding a verified release checkpoint to its designated baseline path is allowed; modifying reference bytes is not.
- **One main factor**: change one main factor before combining improvements. If a confounded change is tested, label it as such and do not claim it as the primary Track A ablation.
- **No invented results**: never invent benchmark scores, GPU timings, paper claims, completed runs, or final CE projections.
- **Checkpoint/resume integrity**: preserve output locks, metadata/hash checks, resume compatibility checks. Do not bypass failed checks by falsifying metadata.

## 4) Baseline / Control (3B ReLU²)

- **Source**: `baselines/3b/` (immutable). Supplied assignment baseline accepted as unchanged control because all four full training-stream SHA256 hashes matched canonical manifest (`baselines/3b/data.sha256`), and tokenizer/validation hashes/protocol matched. No baseline retraining performed.
- **Model**: ReLU² MLP, `d_model=640`, `d_ff=3072`, 146,496,016 params.
- **Final validation CE**: `3.0082439556717873` at step 18,310 / 2,999,910,400 tokens.
- **Validation curve (CE)**:

| Step | Tokens | Baseline CE |
|---:|---:|---:|
| 250 | 40.96M | 5.43700568 |
| 500 | 81.92M | 4.40696581 |
| 750 | 122.88M | 4.04317249 |
| 1000 | 163.84M | 3.87238998 |
| 2000 | 327.68M | 3.59430524 |
| 5000 | 819.20M | 3.36077337 |
| 10000 | 1.6384B | 3.25156553 |
| 15000 | 2.4576B | 3.10229324 |
| 18310 | 2.99991B | 3.0082439556717873 |

Full per-250-step baseline values are in `baselines/3b/metrics.jsonl`.

## 5) SwiGLU Implementation Notes (Parameter-Matched Architecture)

### Hypothesis
Replacing ReLU² with SwiGLU improves representational efficiency (gating) at equal parameter count and equal token budget, yielding lower final full-vocabulary validation CE.

### Code/Config Changes (factor: MLP activation/structure at parity)
- **`model.py`**: added `SwiGLUMLP` (`gate_proj`, `up_proj`, `fc2`; forward `fc2(silu(gate_proj(norm(x))) * up_proj(norm(x)))`), kept `ReLU2MLP`. `MiniPLEConfig` defaults `d_ff=2048`, `mlp_type="swiglu"`. `from_checkpoint()` defaults missing `mlp_type` to `"relu2"` for legacy baseline checkpoints. Block dispatches by `cfg.mlp_type`. Residual `fc2` zero-init preserved.
- **Parameter parity**: `3 * 640 * 2048 == 2 * 640 * 3072 == 3,932,160` per-layer MLP projection params; total model **146,496,016** (measured/reported). Recompute from instantiated model before claiming parity in report.
- **`train.py`**: `--mlp-type {relu2,swiglu}` default `swiglu`; `--d-ff` default resolves by MLP type (2048/3072). `target_reached.pt` saved on first validation CE <= `3.0082439556717873` (secondary evidence, not Track A success). Exact-budget final checkpoint `final_l3_mix.pt` at 18,310.
- **`scripts/train.sh`**: forwards `MLP_TYPE`, `D_FF`; default out `runs/swiglu_3b`; refuses overwrite of existing `target_reached.pt`/metrics without `--resume` as appropriate.
- **Tests/docs**: `tests/test_swiglu_model.py` covers parity, legacy checkpoint loading, causality, zero-init/grad flow, Muon grouping/state round-trip. Docs/PROPOSAL/README/SETUP updated.

### Verification Performed (before full run)
- `python3 scripts/check_starter.py` — PASS
- `python3 scripts/verify_artifacts.py --checkpoints none` — PASS
- `py_compile`, `bash -n`, `git diff --check` — PASS
- Full test suite: `48 tests OK` in `/opt/miniforge3/envs/modified-torch-env/bin/python` (torch 2.14.0+cu130, local CUDA available).
- Modal smoke test app `ap-9evMGiOnUCElozjcRXuXH3` (stopped): ran 48 tests OK on A100; reported `torch 2.8.0+cu128`, `flash_attn 2.8.3.post1`, `NVIDIA A100-SXM4-40GB`.

## 6) Historical Partial Run: Sampled-Softmax SwiGLU

- **Platform**: Modal (modal.com), not `models.com`. Starter plan includes $30/month compute credits; payment method required; workspace budget should be capped at $30.
- **App**: `ap-pKzeqXrexjuFuB4WC1M3sj` (`miniple-swiglu`), launched `modal run --detach modal_train.py` from repo root.
- **Created**: 2026-12-01 07:16 CET. **Stopped manually**: 2026-12-01 10:40 CET. **State**: stopped, 0 tasks.
- **GPU**: A100-40GB (1x), 8 CPU, 32 GiB RAM. **Track C invalid** on this hardware.
- **Volume**: `miniple-store` (v2), remote path `/runs/swiglu_3b/`. Metrics: `/runs/swiglu_3b/metrics.jsonl`.
- **Spend**: ~$9.64 credits used, $0.00 billed at stop time; compute no longer accruing. Remaining credit roughly ~$20.36 (verify with `modal billing summary`).
- **Why stopped**: cost/benefit decision at ~77% completion; no NaN/Inf/OOM; validation deltas were near noise and not clearly winning. Not a crash/protocol violation.

### Runtime Snapshot at Stop
- Last train row: step `14050/18310`, tokens `2,301,952,000`, stage `decay-l3_mix_50`, full softmax, loss ~2.85-2.89 train (not comparable to val CE), tok/s ~186,033, grad norm ~0.2-0.46 observed range, peak mem ~19.24 GiB.
- Last validation: step `14000`, CE `3.1284893229603767` vs baseline `3.13090912`, delta **-0.00241980**.
- `target_reached.pt`: not created. `final_l3_mix.pt`: not created. No final `validation.json` / `evaluation.json`.
- Likely partial artifacts on volume: `latest.pt`, `stage1_end.pt`, `mix_start.pt`, `metrics.jsonl`, `train.log` - verify before use.

### Validation Comparison (candidate - baseline; negative is better)

| Step | Baseline CE | Candidate CE | Delta |
|---:|---:|---:|---:|
| 250 | 5.43700568 | 5.48640653 | +0.04940085 |
| 500 | 4.40696581 | 4.47233655 | +0.06537074 |
| 750 | 4.04317249 | 4.05453013 | +0.01135764 |
| 1000 | 3.87238998 | 3.87409109 | +0.00170111 |
| 1250 | 3.76252402 | 3.76613759 | +0.00361356 |
| 1500 | 3.69083870 | 3.68709335 | -0.00374535 |
| 1750 | 3.63566265 | 3.63379230 | -0.00187034 |
| 2000 | 3.59430524 | 3.59265334 | -0.00165190 |
| 2250 | 3.55116512 | 3.55226462 | +0.00109950 |
| 2500 | 3.52261289 | 3.52390877 | +0.00129588 |
| 2750 | 3.49564545 | 3.49579027 | +0.00014482 |
| 3000 | 3.47299998 | 3.47418307 | +0.00118309 |
| 3250 | 3.45978618 | 3.46111136 | +0.00132518 |
| 3500 | 3.44331805 | 3.44338580 | +0.00006776 |
| 3750 | 3.42596357 | 3.42522068 | -0.00074289 |
| 4000 | 3.40621023 | 3.40871866 | +0.00250843 |
| 4250 | 3.40197154 | 3.40194881 | -0.00002273 |
| 4500 | 3.38641619 | 3.38917235 | +0.00275616 |
| 4750 | 3.37837614 | 3.38001779 | +0.00164165 |
| 5000 | 3.36077337 | 3.36011188 | -0.00066148 |
| 5250 | 3.36232822 | 3.36176765 | -0.00056057 |
| 5500 | 3.35296121 | 3.35163144 | -0.00132977 |
| 5750 | 3.34207160 | 3.33935554 | -0.00271606 |
| 6000 | 3.33279141 | 3.33163957 | -0.00115184 |
| 6250 | 3.31823024 | 3.31945140 | +0.00122116 |
| 6500 | 3.31574029 | 3.31462925 | -0.00111104 |
| 6750 | 3.31264287 | 3.31086014 | -0.00178273 |
| 7000 | 3.30572765 | 3.30566744 | -0.00006022 |
| 7250 | 3.29503102 | 3.29700714 | +0.00197612 |
| 7500 | 3.29442679 | 3.29130366 | -0.00312313 |
| 7750 | 3.28719108 | 3.28570200 | -0.00148908 |
| 8000 | 3.27612680 | 3.28097216 | +0.00484536 |
| 8250 | 3.27497716 | 3.27739666 | +0.00241950 |
| 8500 | 3.26627394 | 3.26706885 | +0.00079491 |
| 8750 | 3.26347580 | 3.26451777 | +0.00104197 |
| 9000 | 3.25793144 | 3.26093888 | +0.00300743 |
| 9250 | 3.25542720 | 3.25877193 | +0.00334473 |
| 9500 | 3.26230122 | 3.26240209 | +0.00010087 |
| 9750 | 3.26456967 | 3.26039463 | -0.00417504 |
| 10000 | 3.25156553 | 3.25490323 | +0.00333770 |
| 10250 | 3.25393958 | 3.25320226 | -0.00073732 |
| 10500 | 3.21023802 | 3.20865534 | -0.00158269 |
| 10750 | 3.20898058 | 3.20979942 | +0.00081884 |
| 11000 | 3.20882163 | 3.20936418 | +0.00054255 |
| 11250 | 3.20259999 | 3.20344912 | +0.00084913 |
| 11500 | 3.19979595 | 3.20132293 | +0.00152697 |
| 11750 | 3.19378839 | 3.19736567 | +0.00357728 |
| 12000 | 3.19540755 | 3.19554406 | +0.00013651 |
| 12250 | 3.18926682 | 3.18946970 | +0.00020287 |
| 12500 | 3.18588626 | 3.18742496 | +0.00153869 |
| 12750 | 3.18914183 | 3.19084481 | +0.00170298 |
| 13000 | 3.16115396 | 3.15792449 | -0.00322947 |
| 13250 | 3.15685473 | 3.15620599 | -0.00064874 |
| 13500 | 3.15028971 | 3.14652171 | -0.00376800 |
| 13750 | 3.14101820 | 3.13652678 | -0.00449142 |
| 14000 | 3.13090912 | 3.12848932 | -0.00241980 |

### Interpretation (factual)
- Early gate passed: at 1k +0.0017, at 2k -0.0017; not worse by >0.10 at both.
- Warmup noise: +0.049/+0.065 at 250/500 are early noise.
- 1k–12.75k: deltas oscillate around zero (mean ~+0.00045, range roughly ±0.005) - no clear advantage.
- 13k–14k (decay/full-softmax/mixture transition region): five consecutive negative deltas, mean ~-0.00291, max magnitude -0.00449. Suggestive but not statistically established (single seed, autocorrelated trajectory, same val set).
- **No final CE**. Cannot claim win/loss vs 3.0082439556717873. Target not reached.

## 7) Other AI Consultation Opinions (User-Provided, 2026-12-01)

These are advisory opinions, not verified results. They were given after sharing the brief above.

| Theme | Consensus / Majority | Notable disagreements / cautions |
|---|---|---|
| Verdict | **Inconclusive/partial; not a proven null, not a win.** Stopping was cost-defensible but scientifically premature. | Some called it "null-leaning"; others emphasized "weak positive trend unresolved". All agreed no final claim possible. |
| 13k–14k negative delta | Interesting but likely within single-seed noise; autocorrelated; cannot extrapolate. | Some gave ~55-65% intuition it might finish below baseline - explicitly subjective, not data-derived. |
| Resume | Most recommended **resume same run** if checkpoint state is complete; cheapest path to a real answer (~$3-4 remaining). | All required verifying optimizer/scheduler/RNG/dataloader/sampler/GradScaler state. If incomplete, do fresh run or write up - do not fake resume. |
| Cost to finish | ~1.05h compute, ~$2.8-3.8 at ~$2.73/hr effective, plus overhead. | One model overestimated as $5-6; actual measured throughput suggests ~$3-4. |
| Best next move | Resume with 15k decision gate; otherwise free offline analysis and honest writeup. | Some ranked "stop and write up" higher if user wants to preserve credit; one suggested diagnostic pilot - but pilot wastes money vs finishing. |
| SwiGLU mechanism | Shazeer GLU Variants motivate SwiGLU, but gains often at fixed/expanded width; parameter parity (d_ff 3072->2048) can cancel benefit. ReLU² is already strong/gated-like. | Muon interaction / matrix-shape scaling suggested as diagnostic hypothesis, not proven. |
| What not to do | No baseline/val/data/seed/schedule/target changes; no Track C claim on A100; no sampled-vs-val CE comparison; no final CE extrapolation; no p-values over correlated checkpoints. | Strong agreement. |
| Schedule/width variants | Possible one-factor follow-ups only after clean completion; require matched controls and careful labeling. | Low priority given remaining credit and unresolved main run. |

## 8) Pre-Resume Rationale (Historical)

**We are not resuming because 0.003 CE is a big effect. It is not.** 0.003 CE is tiny - roughly the observed validation noise scale (delta SD ~0.0022) and far below any claimable margin on a single seed.

**Why resume anyway:**
- $9.64 and 77% of the run are already spent. The remaining 4,260 steps cost ~**$3-4**, not $5-6. Throwing away a near-complete run leaves the actual Track A question unanswered.
- The only protocol-relevant answer is final full-vocab CE at step 18,310. Step 14,000 is not the endpoint; baseline still drops 0.1227 CE from 14k->18,310.
- The current evidence is inconclusive. A tiny late delta can disappear, stay flat, or grow during decay - we cannot know without finishing.

**What the 0.003 / 15k gate means:**
- It is a **stop-loss / falsification guard**, not a success threshold. Baseline at 15k is `3.102293238043785`.
- If after resuming the candidate is clearly worse than baseline at 15k by >~0.003 on two consecutive validations, the remaining decay is unlikely to recover enough to beat 3.00824, so stop and save ~$2-3.
- If it is within noise (around ±0.003), **finish the run** - because "within noise" means unresolved, and completion is cheap.
- The gate protects budget; it does not declare victory. Final success is still only `final CE < 3.0082439556717873`.

**Before any resume:**
1. Verify `latest.pt` exists and contains complete resumable state: model, optimizer/Muon, scheduler/step, dataloader/sampler/CandidateBuilder/sweep offset, Python/NumPy/CPU/CUDA RNG, GradScaler, config/data fingerprint.
2. Confirm resume command restores state and continues counters at expected step (latest train row 14050, last saved latest likely step 14000 - verify).
3. Disclose interruption and 8,192,000 discarded post-checkpoint tokens (14,001-14,050) in ledger/report.
4. Do not restart dataloader from 0. Do not change config/seed/data/schedule.

## 9) Compute / Budget

- **Local**: RTX 2060 6GB cannot run full 3B recipe; local conda env `/opt/miniforge3/envs/modified-torch-env/bin/python`, torch 2.14.0+cu130.
- **Modal**: A100-40GB $2.10/hr, 8 CPU $0.0473/core/hr, 32GiB $0.008/GiB/hr, volume $0.09/GiB/month. Effective ~$2.73/hr. $30 Starter credit; workspace budget cap $30 recommended.
- **Latest billing summary**: $26.57 metered, offset by $26.42 credits and $0.15 free storage, $0 billed; this is account-wide and includes other apps, not a per-run cost.
- **Billing facts**: detached jobs bill while running; `modal app stop <app-id> --yes` stops compute. Volumes persist. No continuous web dashboard monitoring available through CLI except `modal app list/logs` and `modal volume`.

## 10) Operational Commands (Quick Ref)

### Local checks
```bash
python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
/opt/miniforge3/envs/modified-torch-env/bin/python -m unittest discover -s tests -v
```

### Modal
```bash
modal app list
modal app logs ap-lnaQdQqyMAGSDMfwke0db1 --tail 200
modal volume ls miniple-store /runs/swiglu_fullce_3b
modal volume get miniple-store /runs/swiglu_fullce_3b/metrics.jsonl -
modal billing summary
```

### Download / evaluate after completion
```bash
mkdir -p runs
modal volume get miniple-store /runs/swiglu_fullce_3b ./runs/swiglu_fullce_3b
python scripts/evaluate_loss.py --checkpoint runs/swiglu_fullce_3b/final_l3_mix.pt --data-dir baselines/validation --batch-size 20 --out runs/swiglu_fullce_3b/validation.json
python scripts/evaluate.py --checkpoint runs/swiglu_fullce_3b/final_l3_mix.pt --data-dir baselines/validation --batch-size 8 --out runs/swiglu_fullce_3b/evaluation.json
python loss_plots.py runs/swiglu_fullce_3b
```

### Resume caveats
- Use app ID for logs if name lookup fails.
- `modal_train.py` wrapper commits volume every ~2 min and has retries; but verify resume restores full training state before trusting continuation.
- Never launch two containers against same output dir; `max_containers=1` is the guard.

## 11) Agent Working Rules

- Read `README.md`, `docs/PROTOCOL.md`, chosen `docs/TRACKS.md` section, and relevant code before editing. Track/proposal/allocation define the task.
- Keep an experiment ledger: config, command, revision/diff, seed, token budget, hashes, GPU-hours, result, decision. Use `templates/PROPOSAL.md`, `REPORT.md`, `result.json`.
- Change one main factor before combining improvements. Preserve negative results. Never invent scores/timings/claims/runs.
- Treat `baselines/` as immutable. Verify canonical hashes. Keep frozen tokenizer/validation/data order/mixture/seed fixed for Track A control comparisons.
- Do not edit validation bytes, tokenizer, causal context, target alignment, loss normalization, prompts, benchmark examples, or data mixture to improve score.
- Use `rg` for search. Reuse existing helpers/env. No new deps/frameworks without concrete need. No invented CLI flags.
- Check GPU allocation/running jobs before CUDA. Stay within authorized budget. Once run/budget authorized, execute/monitor without repeated same approval. Do not kill others' jobs or change shared GPU settings.
- State what changed, why, what was checked, measured result, and limitations. Distinguish proposed/running/completed/verified. Do not weaken protections to make runs start.
