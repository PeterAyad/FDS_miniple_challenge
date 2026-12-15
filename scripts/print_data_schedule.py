#!/usr/bin/env python3
"""CPU-only dry-run: print and optionally compare data schedules without model/GPU/data reads."""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path


def _import_train_plan():
    """Import plan/simulation functions from train.py.

    If torch/numpy are not installed (common on CPU-only grading machines),
    stub them so the pure schedule-planning functions remain usable.
    """
    try:
        from train import build_data_schedule_plan, format_data_schedule_plan, simulate_data_schedule
        return build_data_schedule_plan, format_data_schedule_plan, simulate_data_schedule
    except ModuleNotFoundError:
        for mod in ['torch', 'torch.nn', 'torch.nn.functional', 'torch.distributed', 'torch.amp',
                    'numpy', 'model', 'muon', 'sampled_softmax', 'data_progress', 'validation_reference']:
            if mod not in sys.modules:
                sys.modules[mod] = types.ModuleType(mod)
        torch = sys.modules['torch']
        torch.Tensor = object
        torch.device = lambda *a, **k: types.SimpleNamespace(type=a[0] if a else 'cpu')
        torch.dtype = object
        torch.no_grad = lambda fn=None: (lambda f: f) if fn is None else fn
        torch.cuda = types.SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda *a, **k: None)
        torch.backends = types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace()), cudnn=types.SimpleNamespace())
        torch.set_float32_matmul_precision = lambda *a, **k: None
        torch.manual_seed = lambda *a, **k: None
        torch.amp = types.SimpleNamespace(GradScaler=lambda *a, **k: None)
        np = sys.modules['numpy']
        np.uint16 = 'uint16'; np.int64 = 'int64'; np.memmap = None
        np.random = types.SimpleNamespace(default_rng=lambda *a, **k: types.SimpleNamespace(integers=lambda *a, **k: 0), seed=lambda *a, **k: None)
        np.ndarray = object
        class _Cfg:
            max_seq_len = 2048
            def __init__(self, **kw): pass
            @staticmethod
            def from_checkpoint(x): return _Cfg()
        sys.modules['model'].MiniPLE = object
        sys.modules['model'].MiniPLEConfig = _Cfg
        sys.modules['muon'].MuonAdamW = object
        sys.modules['sampled_softmax'].CandidateBuilder = object
        sys.modules['sampled_softmax'].pr360_candidate_count = lambda *a, **k: 0
        sys.modules['sampled_softmax'].schedule_transitions = lambda *a, **k: []
        sys.modules['data_progress'].read_progress = lambda *a, **k: {}
        sys.modules['data_progress'].wait_for_tokens = lambda *a, **k: 0
        sys.modules['validation_reference'].VALIDATION_TOKENS = 5_000_001
        sys.modules['validation_reference'].verify_tokenizer_reference = lambda *a, **k: None
        sys.modules['validation_reference'].verify_validation_reference = lambda *a, **k: None
        from train import build_data_schedule_plan, format_data_schedule_plan, simulate_data_schedule
        return build_data_schedule_plan, format_data_schedule_plan, simulate_data_schedule


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-schedule", choices=["baseline", "l3_early_l2_cooldown", "l3_early_600m_l2_cooldown"], default="baseline")
    p.add_argument("--stage1-tokens", type=int, default=2_100_000_000)
    p.add_argument("--decay-tokens", type=int, default=900_000_000)
    p.add_argument("--mix-start-tokens", type=int, default=1_500_000_000)
    p.add_argument("--warmup-tokens", type=int, default=10_000_000)
    p.add_argument("--micro-batch", type=int, default=20)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--compare-baseline", action="store_true", help="Also print baseline plan and assert per-file totals match")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    build_data_schedule_plan, format_data_schedule_plan, simulate_data_schedule = _import_train_plan()

    plan = build_data_schedule_plan(
        data_schedule=args.data_schedule,
        stage1_tokens=args.stage1_tokens,
        decay_tokens=args.decay_tokens,
        mix_start_tokens=args.mix_start_tokens,
        warmup_tokens=args.warmup_tokens,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        seq_len=args.seq_len,
    )
    sim = simulate_data_schedule(plan)
    if args.json:
        print(json.dumps({"plan": plan, "simulation": sim}, indent=2, default=str))
    else:
        print(format_data_schedule_plan(plan))
        print("simulated per-file microbatch totals:")
        for name in ("stage1_l2", "decay_l2", "qa", "style"):
            count = int(sim["source_microbatches"][name])
            print(f"  - {name}: {count:,} microbatches ({count * plan['micro_batch'] * plan['seq_len']:,} tokens)")
        print("simulated phase boundaries:")
        for b in sim["phase_boundaries"]:
            print(f"  - step {b['step']:,}: {b['phase']}")

    if args.compare_baseline:
        baseline = build_data_schedule_plan(
            data_schedule="baseline",
            stage1_tokens=args.stage1_tokens,
            decay_tokens=args.decay_tokens,
            mix_start_tokens=args.mix_start_tokens,
            warmup_tokens=args.warmup_tokens,
            micro_batch=args.micro_batch,
            grad_accum=args.grad_accum,
            seq_len=args.seq_len,
        )
        base_sim = simulate_data_schedule(baseline)
        print("\n=== baseline comparison ===")
        print(format_data_schedule_plan(baseline))
        if sim["source_microbatches"] != base_sim["source_microbatches"]:
            raise SystemExit(
                f"PER-FILE TOTAL MISMATCH: variant={sim['source_microbatches']} baseline={base_sim['source_microbatches']}"
            )
        print("OK: per-file microbatch totals match baseline exactly.")


if __name__ == "__main__":
    main()
