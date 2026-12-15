# Track D Experiment Ledger (l3_early_l2_cooldown)

## Pilot (COMPLETED 2026-12-06)

- Source commit: `e80c2dd662e0921627cbd46da7ae5254cda32a6a` (branch `track-d`), verified on box via `git rev-parse HEAD`.
- Vast instance id: `64428521` (1x RTX 3090 24GB, on-demand, verified, 7.4 Gbps down, 99.5% rel).
- GPU / driver: NVIDIA GeForce RTX 3090, driver `580.126.09` (CUDA 12.8).
- Host CPU: AMD EPYC 7532 32-Core (16 effective cores).
- Env: python 3.12.16, torch 2.8.0+cu128, flash-attn 2.8.3.post1, liger-kernel 0.8.4. `environment.txt` saved on box.
- $/hr (dph_total): `0.23525925925925925`.
- Pilot config: OUT_DIR=runs/trackd_l3early_pilot, DATA_SCHEDULE=l3_early_l2_cooldown, STAGE1_TOKENS=2949120, DECAY_TOKENS=983040, MIX_START_TOKENS=2293760, WARMUP_TOKENS=327680, CUDA_VISIBLE_DEVICES=0 (24 steps, 3,932,160 tokens).
- Result: PASS.
  - mix_start.pt saved at boundary step 10 (effective data-mix boundary = W); stage1_end.pt at step 18; final_l3_mix.pt exists.
  - validation CE finite: 7.4904 (full_vocabulary=True), ppl 1790.76.
  - tok/s: sampled-softmax (stable) ~85,013; full-softmax (cooldown) ~4,995 (short 6-step decay + autotune, not representative of full run).
  - no crash; metrics events: start, train(1,10,20), validation(24), complete.
- Stage labels observed: `stable-L2_early` (phase A, step<=10), `decay-L2_cooldown` (phase C, step 20). Phase B label (`stable-l3_mix_early`) not printed because train log interval (10) skipped steps 11–18; boundary transitions are confirmed by checkpoints (mix_start.pt@10, stage1_end.pt@18).

## Full run (launched 2026-12-06 17:41 UTC)

- Command: `OUT_DIR=runs/trackd_l3early_3b DATA_SCHEDULE=l3_early_l2_cooldown CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh`
- Seed 1337, token budget 2,999,910,400 (18,310 steps).
- Projected: ~10.5 h (baseline reference; sampled-softmax stable ~6.9 h + full-softmax cooldown) at $0.235/hr ≈ $2.47 (+80GB disk). NOTE: pilot full-softmax tok/s (4,995) is unreliable (6-step decay), so use baseline 10.49 h as the projection.
- Data hashes: `(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)` -> decay_l3_qa.bin OK, decay_l3_style.bin OK, stage1_l2.bin OK, tokenizer.json OK, val_l2.bin OK.
- validate-data-only: PASS. check_starter.py: PASS. verify_artifacts.py --checkpoints none: PASS. unittest: 54/54 OK.
- Result: see RESULT section.

## Spend
- Vast credit at pilot completion: 9.3796 (started 10.00). Spend so far ≈ $0.62 (including earlier destroyed stuck instances).

## Failed instances (attempts, no training work done)
- `64412306`: 1x RTX 3090, stuck on `pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel` image pull (~30 min), never reached SSH. Destroyed.
- `64417047`: 1x RTX 3090, stuck on image pull ("Retrying in 1 second") (~28 min), never reached SSH. Destroyed.
- `64422310` / `64422652`: early attempts on `vastai/base-image` / re-rent; `64422652` reached SSH but was replaced for better network speed (see full-run instance `64428521`).
- Failed-attempt cost ≈ $0.09 total (approximate; from credit delta before the working instance).

## Cost split
- Full run (`64428521`): 10.22 h × $0.235/hr ≈ $2.40.
- Total Vast spend (all instances): $3.86 ($10.00 → $6.14).
- Failed/stuck instances: ~$0.09; setup/download on working instance: remainder (~$1.37, not separately itemized).

## Pre-registration note
- The pre-registered thresholds below were written before launch (launch time recorded above: 2026-12-06 17:41 UTC).
GPU-hours start (UTC): 2026-12-06 17:41:22 UTC (epoch 1796578882)
## Pre-registered thresholds (Track A, fixed validation CE, batch-20 BF16)
- success: final CE <= 2.998
- inconclusive: within +/-0.01 of control 3.0082439556717873 (i.e. [2.9982439, 3.0182439])
- refuted: final CE > 3.018
- Control reference: 3.0082439556717873 (supplied 3B baseline).
- Cooldown tok/s guard: if full-softmax cooldown tok/s < 30k for > 10 min after ~step 12900, stop and report.

## Full run RESULT (COMPLETED 2026-12-07)

- Final fixed CE (batch-20 BF16, frozen evaluator): **2.9890720024704933**
- Control: 3.0082439556717873. Delta: **-0.01917** (lower = better) -> **SUCCESS** (<= 2.998).
- Trainer final validation CE == validation.json CE (diff 0.0).
- Benchmarks (exact metric keys, candidate vs baseline; values from evaluation.json):

| Task | Metric | Candidate | Cand stderr | Baseline | Base stderr |
|---|---|---|---|---|---|
| HellaSwag | acc_norm,none | 0.330013941446 | 0.00469257 | 0.326030671181 | 0.00467801 |
| PIQA | acc,none | 0.641458106638 | 0.0111892 | 0.648531011970 | 0.0111392 |
| ARC-Easy | acc,none | 0.543771043771 | 0.0102204 | 0.546296296296 | 0.0102157 |
| ARC-Challenge | acc_norm,none | 0.274744027304 | 0.0130446 | 0.263651877133 | 0.0128759 |

  (n: HellaSwag 10042, PIQA 1838, ARC-Easy 2376, ARC-Challenge 1172; truncated_requests 0 for both; batch 8, bf16.)
- Cooldown tok/s: ~75.5k full-softmax (>= 30k guard OK).
- Wall time: 10.22 h. GPU-hours: 10.22 (1x RTX 3090). Full-run GPU cost: ~$2.40.
- Total Vast spend (all instances): $10.00 - $6.14 = $3.86.
- final_l3_mix.pt sha256: 1f395762aaaee69a370785cc9d8b1ef501c3cf02ca1453f341d2a48b63f82446 (local verified matches box).
- source_tokens_seen exact; total tokens 2,999,910,400.
- val CE steps 250..5250 vs baseline: max abs diff 0.0023276 (step 1250).

## Corrections
- An earlier analysis mislabeled ARC-Easy acc_norm (0.4747) as "acc"; the verified ARC-Easy acc is 0.5438 (acc,none). The verified benchmark table above is authoritative.

## Dose-response run (branch track-d-l3early600m) — l3_early_600m_l2_cooldown

- Change: new DATA_SCHEDULE `l3_early_600m_l2_cooldown`; L3 window starts at W = 2*stage1_steps//7
  = 3662 (599,992,320 tokens) instead of 5493; window 7324 steps ends at 10986; pure-L2 tail
  [10986, 12817); pure-L2 cooldown [12817, 18310). Per-file totals asserted identical to baseline.
- Pre-registered vs candidate 2.9890720024704933: beat -> trend; within +/-0.005 -> saturation.
- Status: code + tests + docs done; pilot on vast.ai pending; FULL RUN NOT AUTHORIZED YET.

### Pilot l3_early_600m_l2_cooldown (COMPLETED 2026-12-14, instance 65882027)

- Offer 43659407 (Spain, RTX 3090 24GB, driver 620.73.04, dph_total 0.3311 incl. disk; GPU rate $0.2566/hr), image ubuntu:24.04 + apt python3.12 (pytorch image shipped py3.11; install.sh requires 3.12).
- Commit on box: 2ad81c4aa250c64b7556fe0cf95ce6816e47f80a (branch track-d-l3early600m).
- Setup: check_starter PASS, verify_artifacts --checkpoints none PASS, install.sh OK (torch 2.8.0+cu128, flash-attn 2.8.3.post1), unittest 57/57 OK, data SHA256 all OK, validate-data-only PASS.
- Dry-run: W=3662, window [3662,10986), tail [10986,12817), cooldown [12817,18310); per-file totals == baseline (36,620/21,972/7,324/7,324).
- Pilot (24 steps, 3,932,160 tokens): PASS. Phases observed A(L2_early) -> B(l3_mix_early) -> B2(L2_tail) -> C(L2_cooldown); mix_start.pt@5, stage1_end.pt@18, final_l3_mix.pt; final full-vocab val CE 7.4966 (finite); sampled ~78k tok/s, cooldown full-softmax ~4.8k tok/s (short decay, not representative); peak VRAM 19.25 GiB; source_tokens_seen exact: 2,293,760 / 327,680 / 327,680 / 327,680.
- FULL RUN NOT STARTED (awaiting explicit approval). Instance left running for immediate launch.

### Instance lifecycle note (2026-12-14)

- Instance 65882027 DESTROYED after pilot PASS (user decision: recreate same offer later instead of paying idle ~$0.33/hr). Credit after destroy: $5.07.
- To recreate at full-run time: search offers `gpu_name=RTX_3090 num_gpus=1 verified=True disk_space>=150` sorted by dph_total, prefer the Spain host profile (was offer 43659407, $0.2566/hr GPU rate, ~6.2 Gbps down, 325 GB disk); image `ubuntu:24.04` + `apt-get install -y git curl ca-certificates build-essential python3.12-venv python3.12-dev`; attach ssh key id 2434906 (id_github) via `vastai attach ssh`; clone via `git@github.com:PeterAyad/FDS_miniple_challenge.git` branch track-d-l3early600m; then setup2 steps (check_starter, verify_artifacts, install.sh, unittest, download_data, validate-data-only). Full run only on explicit approval.

## FULL RUN l3_early_600m_l2_cooldown (AUTHORIZED + LAUNCHED 2026-12-14)

- Instance 65916210 (offer 55026879, Quebec, RTX 3090 24GB, driver 610.57.04, GPU rate $0.2547/hr, 2.3 Gbps down), image ubuntu:24.04, branch track-d-l3early600m.
- Command: `GPU_ID=0 OUT_DIR=runs/trackd_l3early600m_3b DATA_SCHEDULE=l3_early_600m_l2_cooldown bash scripts/train.sh`
- Seed 1337, budget 2,999,910,400 tokens (18,310 steps), seed/budget/schedule identical to winning run except data order.
- Pre-registered vs candidate 2.9890720024704933 (batch-20 BF16 frozen evaluator):
  beat -> dose-response trend; within +/-0.005 -> saturation at W=5493; cooldown full-softmax guard >= 30k tok/s after ~step 12900.
- Control reference: 3.0082439556717873 (supplied 3B baseline, not retrained; parity hashes verified).

## FULL RUN l3_early_600m_l2_cooldown RESULT (COMPLETED 2026-12-15 10:10 UTC, instance 65916210)

- Final fixed CE (batch-20 BF16 frozen evaluator): **2.9864973425865173** (ppl 19.8162)
- vs control 3.0082439556717873: delta **-0.02175**; vs W=5493 candidate 2.9890720024704933: delta **-0.00257** -> TREND (pre-registered: beat = trend).
- 18,310 steps, 2,999,910,400 tokens; source_tokens_seen exact (1,499,955,200 / 899,973,120 / 299,991,040 / 299,991,040); trainer==evaluator CE.
- GPU-hours 10.34 (2026-12-14 23:49:47 -> 2026-12-15 10:10:02 UTC), peak VRAM 19.25 GiB, cooldown ~75.5k tok/s.
- final_l3_mix.pt sha256 54c3cf87b331061dec8da085622ceed7ce58bfb6907b885010d975f1d0e371ff.
- Benchmarks (batch 8 bf16, x100): HellaSwag acc_norm 33.21, PIQA acc 64.58, ARC-Easy acc 54.21, ARC-Challenge acc_norm 26.96 (all within ~1 stderr of both references).
- Note: data download needed curl pre-fetch on this host (urlopen read timeout); parts SHA256-verified before install. requirements-eval.txt installed for lm_eval benchmarks.

- Instance 65916210 destroyed after completion + artifact sync (2026-12-15); remaining credit $0.14. Checkpoint NOT downloaded (slow host upload); sha256 recorded above, run fully reproducible from branch track-d-600m-clean @ 9db0e17.
