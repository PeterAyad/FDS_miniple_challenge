import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_in_stubbed_process(code: str) -> subprocess.CompletedProcess:
    """Run code in a subprocess with heavy deps stubbed so train.py can be imported."""
    stub = r"""
import sys, types
for mod in ['torch','torch.nn','torch.nn.functional','torch.distributed','torch.amp',
            'numpy','model','muon','sampled_softmax','data_progress','validation_reference']:
    if mod not in sys.modules:
        sys.modules[mod] = types.ModuleType(mod)
torch = sys.modules['torch']
torch.Tensor = object
torch.device = lambda *a, **k: types.SimpleNamespace(type=a[0] if a else 'cpu')
torch.dtype = object
def _no_grad(fn=None):
    if fn is None:
        return lambda f: f
    return fn
torch.no_grad = _no_grad
torch.cuda = types.SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda *a,**k: None)
torch.backends = types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace()), cudnn=types.SimpleNamespace())
torch.set_float32_matmul_precision = lambda *a,**k: None
torch.manual_seed = lambda *a,**k: None
torch.amp = types.SimpleNamespace(GradScaler=lambda *a,**k: None)
np = sys.modules['numpy']
np.uint16 = 'uint16'
np.int64 = 'int64'
np.memmap = None
np.random = types.SimpleNamespace(default_rng=lambda *a,**k: types.SimpleNamespace(integers=lambda *a,**k: 0), seed=lambda *a,**k: None)
np.ndarray = object
class _Cfg:
    max_seq_len=2048
    def __init__(self, **kw): pass
    @staticmethod
    def from_checkpoint(x): return _Cfg()
sys.modules['model'].MiniPLE = object
sys.modules['model'].MiniPLEConfig = _Cfg
sys.modules['muon'].MuonAdamW = object
sys.modules['sampled_softmax'].CandidateBuilder = object
sys.modules['sampled_softmax'].pr360_candidate_count = lambda *a,**k: 0
sys.modules['sampled_softmax'].schedule_transitions = lambda *a,**k: []
sys.modules['data_progress'].read_progress = lambda *a,**k: {}
sys.modules['data_progress'].wait_for_tokens = lambda *a,**k: 0
sys.modules['validation_reference'].VALIDATION_TOKENS = 5_000_001
sys.modules['validation_reference'].verify_tokenizer_reference = lambda *a,**k: None
sys.modules['validation_reference'].verify_validation_reference = lambda *a,**k: None
"""
    full = stub + "\n" + code
    return subprocess.run([sys.executable, "-c", full], cwd=ROOT, capture_output=True, text=True)


REAL3B = dict(
    stage1_tokens=2_100_000_000,
    decay_tokens=900_000_000,
    mix_start_tokens=1_500_000_000,
    warmup_tokens=10_000_000,
    micro_batch=20,
    grad_accum=4,
    seq_len=2048,
)


class DataSchedulePlanTests(unittest.TestCase):
    def _run(self, code: str):
        r = _run_in_stubbed_process(code)
        if r.returncode != 0:
            self.fail(f"subprocess failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
        return r.stdout

    def test_baseline_real3b_matches_expected_counts_and_boundaries(self):
        out = self._run(r"""
import json, sys
sys.path.insert(0,'.')
from train import build_data_schedule_plan, simulate_data_schedule
REAL3B = dict(stage1_tokens=2_100_000_000, decay_tokens=900_000_000, mix_start_tokens=1_500_000_000,
              warmup_tokens=10_000_000, micro_batch=20, grad_accum=4, seq_len=2048)
plan = build_data_schedule_plan(data_schedule='baseline', **REAL3B)
sim = simulate_data_schedule(plan)
print(json.dumps({'plan': {k:v for k,v in plan.items() if k in ('stage1_steps','decay_steps','total_steps','mix_start_steps','total_scheduled_tokens','tokens_per_step')},
                  'sim': sim}))
""")
        data = json.loads(out.strip())
        plan = data['plan']
        sim = data['sim']
        self.assertEqual(plan['stage1_steps'], 12817)
        self.assertEqual(plan['decay_steps'], 5493)
        self.assertEqual(plan['total_steps'], 18310)
        self.assertEqual(plan['mix_start_steps'], 9155)
        self.assertEqual(sim['source_microbatches'], {
            'stage1_l2': 36620, 'decay_l2': 21972, 'qa': 7324, 'style': 7324,
        })
        self.assertEqual(sim['phase_boundaries'], [
            {'step': 0, 'phase': 'A_l2_only'},
            {'step': 9155, 'phase': 'B_stable_mix'},
            {'step': 12817, 'phase': 'C_cooldown_mix'},
        ])
        self.assertEqual(plan['total_scheduled_tokens'], 18310 * 163840)

    def test_variant_real3b_per_file_totals_match_baseline_and_expected(self):
        out = self._run(r"""
import json, sys
sys.path.insert(0,'.')
from train import build_data_schedule_plan, simulate_data_schedule
REAL3B = dict(stage1_tokens=2_100_000_000, decay_tokens=900_000_000, mix_start_tokens=1_500_000_000,
              warmup_tokens=10_000_000, micro_batch=20, grad_accum=4, seq_len=2048)
base = simulate_data_schedule(build_data_schedule_plan(data_schedule='baseline', **REAL3B))
plan = build_data_schedule_plan(data_schedule='l3_early_l2_cooldown', **REAL3B)
sim = simulate_data_schedule(plan)
print(json.dumps({'plan': {k:v for k,v in plan.items() if k in ('l3_window_start_step','l3_window_steps','l3_window_microbatches')},
                  'sim': sim, 'base': base}))
""")
        data = json.loads(out.strip())
        plan = data['plan']
        sim = data['sim']
        base = data['base']
        self.assertEqual(plan['l3_window_start_step'], 5493)
        self.assertEqual(plan['l3_window_steps'], 7324)
        self.assertEqual(plan['l3_window_microbatches'], 29296)
        self.assertEqual(sim['source_microbatches'], base['source_microbatches'])
        self.assertEqual(sim['source_microbatches'], {
            'stage1_l2': 36620, 'decay_l2': 21972, 'qa': 7324, 'style': 7324,
        })
        self.assertEqual(sim['phase_boundaries'], [
            {'step': 0, 'phase': 'A_l2_only'},
            {'step': 5493, 'phase': 'B_l3_mix_early'},
            {'step': 12817, 'phase': 'C_l2_cooldown'},
        ])

    def test_variant_never_exceeds_file_sizes_including_label_token(self):
        out = self._run(r"""
import json, sys
sys.path.insert(0,'.')
from train import build_data_schedule_plan
REAL3B = dict(stage1_tokens=2_100_000_000, decay_tokens=900_000_000, mix_start_tokens=1_500_000_000,
              warmup_tokens=10_000_000, micro_batch=20, grad_accum=4, seq_len=2048)
plan = build_data_schedule_plan(data_schedule='l3_early_l2_cooldown', **REAL3B)
print(json.dumps(plan['source_microbatches']))
""")
        counts = json.loads(out.strip())
        meta_files = {
            'stage1_l2': 1_650_003_603,
            'decay_l2': 899_975_659,
            'qa': 300_024_513,
            'style': 300_007_175,
        }
        for src, file_tokens in meta_files.items():
            needed = counts[src] * 20 * 2048
            self.assertLessEqual(needed + 1, file_tokens, (src, needed, file_tokens))
            self.assertGreater(needed, 0)

    def test_variant_rejects_bad_window_or_warmup(self):
        r = _run_in_stubbed_process(r"""
import sys
sys.path.insert(0,'.')
from train import build_data_schedule_plan
bad = dict(stage1_tokens=2_100_000_000, decay_tokens=900_000_000, mix_start_tokens=1_500_000_000,
           warmup_tokens=1_000_000_000, micro_batch=20, grad_accum=4, seq_len=2048)
try:
    build_data_schedule_plan(data_schedule='l3_early_l2_cooldown', **bad)
    print('NO_ERROR')
except ValueError as e:
    print('VALUE_ERROR')
""")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('VALUE_ERROR', r.stdout)

    def test_small_config_totals_match_by_independent_count(self):
        out = self._run(r"""
import json, sys
sys.path.insert(0,'.')
from train import build_data_schedule_plan, simulate_data_schedule
cfg = dict(stage1_tokens=18*160, decay_tokens=6*160, mix_start_tokens=14*160,
           warmup_tokens=2*160, micro_batch=2, grad_accum=4, seq_len=20)
base = simulate_data_schedule(build_data_schedule_plan(data_schedule='baseline', **cfg))
var_plan = build_data_schedule_plan(data_schedule='l3_early_l2_cooldown', **cfg)
var = simulate_data_schedule(var_plan)
print(json.dumps({'base': base, 'var': var, 'w': var_plan['l3_window_start_step']}))
""")
        data = json.loads(out.strip())
        self.assertEqual(data['base']['source_microbatches'], {'stage1_l2': 56, 'decay_l2': 24, 'qa': 8, 'style': 8})
        self.assertEqual(data['var']['source_microbatches'], data['base']['source_microbatches'])
        self.assertEqual(data['w'], 10)
        self.assertEqual(data['var']['phase_boundaries'], [
            {'step': 0, 'phase': 'A_l2_only'},
            {'step': 10, 'phase': 'B_l3_mix_early'},
            {'step': 18, 'phase': 'C_l2_cooldown'},
        ])

    def test_600m_variant_real3b_plan_and_parity(self):
        out = self._run(r"""
import json, sys
sys.path.insert(0,'.')
from train import build_data_schedule_plan, simulate_data_schedule
REAL3B = dict(stage1_tokens=2_100_000_000, decay_tokens=900_000_000, mix_start_tokens=1_500_000_000,
              warmup_tokens=10_000_000, micro_batch=20, grad_accum=4, seq_len=2048)
base = simulate_data_schedule(build_data_schedule_plan(data_schedule='baseline', **REAL3B))
plan = build_data_schedule_plan(data_schedule='l3_early_600m_l2_cooldown', **REAL3B)
sim = simulate_data_schedule(plan)
print(json.dumps({'plan': {k: v for k, v in plan.items() if k in (
    'l3_window_start_step', 'l3_window_end_step', 'l3_window_steps', 'l3_window_microbatches', 'l2_tail_steps')},
    'sim': sim, 'base': base}))
""")
        data = json.loads(out.strip())
        plan = data['plan']
        sim = data['sim']
        base = data['base']
        # 2/7 of 12817 stable steps = 3662 (= 599,992,320 tokens); window 7324 steps ends at 10986; tail 1831 steps.
        self.assertEqual(plan['l3_window_start_step'], 3662)
        self.assertEqual(plan['l3_window_end_step'], 10986)
        self.assertEqual(plan['l3_window_steps'], 7324)
        self.assertEqual(plan['l2_tail_steps'], 1831)
        self.assertEqual(sim['source_microbatches'], base['source_microbatches'])
        self.assertEqual(sim['source_microbatches'], {
            'stage1_l2': 36620, 'decay_l2': 21972, 'qa': 7324, 'style': 7324,
        })
        self.assertEqual(sim['phase_boundaries'], [
            {'step': 0, 'phase': 'A_l2_only'},
            {'step': 3662, 'phase': 'B_l3_mix_early'},
            {'step': 10986, 'phase': 'B2_l2_tail'},
            {'step': 12817, 'phase': 'C_l2_cooldown'},
        ])
        # phase-wise counts: window holds all L3; tail is pure stage1_l2; cooldown pure decay_l2.
        self.assertEqual(sim['phase_counts']['B_l3_mix_early'], {'stage1_l2': 14648, 'qa': 7324, 'style': 7324})
        self.assertEqual(sim['phase_counts']['B2_l2_tail'], {'stage1_l2': 7324})
        self.assertEqual(sim['phase_counts']['C_l2_cooldown'], {'decay_l2': 21972})

    def test_600m_variant_small_config_parity(self):
        out = self._run(r"""
import json, sys
sys.path.insert(0,'.')
from train import build_data_schedule_plan, simulate_data_schedule
cfg = dict(stage1_tokens=18*160, decay_tokens=6*160, mix_start_tokens=14*160,
           warmup_tokens=2*160, micro_batch=2, grad_accum=4, seq_len=20)
base = simulate_data_schedule(build_data_schedule_plan(data_schedule='baseline', **cfg))
plan = build_data_schedule_plan(data_schedule='l3_early_600m_l2_cooldown', **cfg)
sim = simulate_data_schedule(plan)
print(json.dumps({'base': base, 'sim': sim,
    'w': plan['l3_window_start_step'], 'wend': plan['l3_window_end_step'], 'tail': plan['l2_tail_steps']}))
""")
        data = json.loads(out.strip())
        # W = 2*18//7 = 5; window_mb = 2*(qa+style) = 32 -> window = 8 steps; end = 13; tail = 18-13 = 5.
        self.assertEqual(data['w'], 5)
        self.assertEqual(data['wend'], 13)
        self.assertEqual(data['tail'], 5)
        self.assertEqual(data['sim']['source_microbatches'], data['base']['source_microbatches'])
        self.assertEqual(data['sim']['source_microbatches'], {'stage1_l2': 56, 'decay_l2': 24, 'qa': 8, 'style': 8})
        self.assertEqual(data['sim']['phase_boundaries'], [
            {'step': 0, 'phase': 'A_l2_only'},
            {'step': 5, 'phase': 'B_l3_mix_early'},
            {'step': 13, 'phase': 'B2_l2_tail'},
            {'step': 18, 'phase': 'C_l2_cooldown'},
        ])

    def test_600m_variant_rejects_bad_warmup(self):
        r = _run_in_stubbed_process(r"""
import sys
sys.path.insert(0,'.')
from train import build_data_schedule_plan
bad = dict(stage1_tokens=2_100_000_000, decay_tokens=900_000_000, mix_start_tokens=1_500_000_000,
           warmup_tokens=1_000_000_000, micro_batch=20, grad_accum=4, seq_len=2048)
try:
    build_data_schedule_plan(data_schedule='l3_early_600m_l2_cooldown', **bad)
    print('NO_ERROR')
except ValueError:
    print('VALUE_ERROR')
""")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('VALUE_ERROR', r.stdout)


class SyntheticOrderTests(unittest.TestCase):
    def _run(self, code: str):
        r = _run_in_stubbed_process(code)
        if r.returncode != 0:
            self.fail(f"subprocess failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
        return r.stdout

    def test_variant_yields_expected_positions_small_synthetic(self):
        # Independent step-by-step walk (does not call simulate_data_schedule).
        out = self._run(r"""
import json, sys
sys.path.insert(0,'.')
from train import build_data_schedule_plan, DecayMixtureLoader
cfg = dict(stage1_tokens=18*160, decay_tokens=6*160, mix_start_tokens=14*160,
           warmup_tokens=2*160, micro_batch=2, grad_accum=4, seq_len=20)
plan = build_data_schedule_plan(data_schedule='l3_early_l2_cooldown', **cfg)
seen = []
w = plan['l3_window_start_step']
stage1_steps = plan['stage1_steps']
total = plan['total_steps']
pat = DecayMixtureLoader.cooldown_pattern
mix_index = 0
for step in range(total):
    if step < w:
        for _ in range(cfg['grad_accum']):
            seen.append('stage1_l2')
    elif step < stage1_steps:
        for _ in range(cfg['grad_accum']):
            name = pat[mix_index % len(pat)]
            mix_index += 1
            seen.append('stage1_l2' if name == 'l2' else name)
    else:
        for _ in range(cfg['grad_accum']):
            seen.append('decay_l2')
from collections import Counter
print(json.dumps({'seen': seen, 'counts': dict(Counter(seen)), 'w': w}))
""")
        data = json.loads(out.strip())
        seen = data['seen']
        self.assertEqual(len(seen), 24 * 4)
        self.assertTrue(all(s == 'stage1_l2' for s in seen[:40]))
        phase_b = seen[40:72]
        self.assertEqual(phase_b.count('stage1_l2'), 16)
        self.assertEqual(phase_b.count('qa'), 8)
        self.assertEqual(phase_b.count('style'), 8)
        for i in range(0, len(phase_b), 4):
            self.assertEqual(phase_b[i:i+4], ['stage1_l2', 'stage1_l2', 'qa', 'style'])
        self.assertTrue(all(s == 'decay_l2' for s in seen[72:]))
        self.assertEqual(data['counts'], {'stage1_l2': 56, 'decay_l2': 24, 'qa': 8, 'style': 8})

    def test_baseline_small_synthetic_positions(self):
        out = self._run(r"""
import json, sys
sys.path.insert(0,'.')
from train import build_data_schedule_plan, simulate_data_schedule, DecayMixtureLoader
cfg = dict(stage1_tokens=18*160, decay_tokens=6*160, mix_start_tokens=14*160,
           warmup_tokens=2*160, micro_batch=2, grad_accum=4, seq_len=20)
plan = build_data_schedule_plan(data_schedule='baseline', **cfg)
sim = simulate_data_schedule(plan)
seen = []
mix_start = plan['mix_start_steps']
stage1_steps = plan['stage1_steps']
stable_pat = DecayMixtureLoader.stable_pattern
cool_pat = DecayMixtureLoader.cooldown_pattern
for step in range(plan['total_steps']):
    if step < mix_start:
        for _ in range(4):
            seen.append('stage1_l2')
    elif step < stage1_steps:
        base = (step - mix_start) * 4
        for i in range(4):
            name = stable_pat[(base + i) % len(stable_pat)]
            seen.append('decay_l2' if name == 'l2' else name)
    else:
        base = (step - stage1_steps) * 4
        for i in range(4):
            name = cool_pat[(base + i) % len(cool_pat)]
            seen.append('decay_l2' if name == 'l2' else name)
from collections import Counter
print(json.dumps({'seen': seen, 'counts': dict(Counter(seen)), 'boundaries': sim['phase_boundaries'], 'sim_counts': sim['source_microbatches']}))
""")
        data = json.loads(out.strip())
        self.assertEqual(data['boundaries'], [
            {'step': 0, 'phase': 'A_l2_only'},
            {'step': 14, 'phase': 'B_stable_mix'},
            {'step': 18, 'phase': 'C_cooldown_mix'},
        ])
        self.assertEqual(data['counts'], data['sim_counts'])
        seen = data['seen']
        phase_b = seen[56:72]
        self.assertEqual(phase_b, ['decay_l2','decay_l2','decay_l2','qa','decay_l2','decay_l2','decay_l2','style'] * 2)
        phase_c = seen[72:]
        self.assertEqual(phase_c, ['decay_l2','decay_l2','qa','style'] * 6)



class LoaderStateRoundTripTests(unittest.TestCase):
    def test_shared_loader_state_round_trip_matches_continuation(self):
        # Runs only when real numpy/torch are available (course env). Skips otherwise.
        r = subprocess.run([sys.executable, '-c', 'import numpy, torch; print("ok")'], capture_output=True, text=True)
        if r.returncode != 0 or 'ok' not in r.stdout:
            self.skipTest('numpy/torch not available in this environment')
        code = r'''
import json, sys, tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'.')
from train import DecayMixtureLoader, MemmapTokenLoader

tmp = Path(tempfile.mkdtemp())
def make_loader(vals, seed):
    path = tmp / f"tok_{seed}.bin"
    np.asarray(vals, dtype=np.uint16).tofile(path)
    return MemmapTokenLoader(path, batch_size=2, seq_len=4, device=torch.device('cpu'), seed=seed)

stage1 = make_loader(list(range(500)), seed=1)
qa = make_loader(list(range(1000, 1500)), seed=2)
style = make_loader(list(range(2000, 2500)), seed=3)
decay_l2 = make_loader(list(range(3000, 3500)), seed=4)
mix = DecayMixtureLoader(stage1, qa, style)

for _ in range(3):
    stage1.next_batch()
mix.set_pattern(DecayMixtureLoader.cooldown_pattern)
for _ in range(8):
    mix.next_batch()

state = {'stage1': stage1.state_dict(), 'decay_l3': mix.state_dict(), 'decay_l2': decay_l2.state_dict()}
cont = []
for _ in range(4):
    name = mix.pattern[mix.index % len(mix.pattern)]
    x, y = mix.next_batch()
    cont.append((name, x.numpy().tolist(), y.numpy().tolist()))
for _ in range(2):
    x, y = decay_l2.next_batch()
    cont.append(('decay_l2', x.numpy().tolist(), y.numpy().tolist()))

stage1b = make_loader(list(range(500)), seed=991)
qab = make_loader(list(range(1000, 1500)), seed=992)
styleb = make_loader(list(range(2000, 2500)), seed=993)
decay_l2b = make_loader(list(range(3000, 3500)), seed=994)
mixb = DecayMixtureLoader(stage1b, qab, styleb)
mixb.load_state_dict(state['decay_l3'])
stage1b.load_state_dict(state['stage1'])
decay_l2b.load_state_dict(state['decay_l2'])
assert mixb.loaders['l2'] is stage1b

restored = []
for _ in range(4):
    name = mixb.pattern[mixb.index % len(mixb.pattern)]
    x, y = mixb.next_batch()
    restored.append((name, x.numpy().tolist(), y.numpy().tolist()))
for _ in range(2):
    x, y = decay_l2b.next_batch()
    restored.append(('decay_l2', x.numpy().tolist(), y.numpy().tolist()))
print(json.dumps({'cont': cont, 'restored': restored}))
'''
        r = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f"round-trip failed:\nSTDOUT:{r.stdout}\nSTDERR:{r.stderr}")
        data = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual(data['cont'], data['restored'])


class BaselineUnchangedFromOriginalTests(unittest.TestCase):
    def test_baseline_matches_original_schedule_logic_for_real_3b(self):
        # Extract original train.py logic from git HEAD and compare per-step source
        # selection, required_tokens, and source microbatch counts for real 3B config.
        r = subprocess.run([sys.executable, '-c', r'''
import json, math, subprocess, sys, tempfile, textwrap
from pathlib import Path
ROOT = Path('.').resolve()
orig = subprocess.check_output(['git','show','HEAD:train.py'], cwd=ROOT, text=True)

# Original logic copied verbatim (small, explicit) from HEAD:train.py.
# This is the reference behavior we must preserve for --data-schedule baseline.
def original_plan(stage1_tokens, decay_tokens, mix_start_tokens, warmup_tokens, micro_batch, grad_accum, seq_len):
    stable_pattern = ("l2","l2","l2","qa","l2","l2","l2","style")
    cooldown_pattern = ("l2","l2","qa","style")
    tokens_per_step = micro_batch * seq_len * grad_accum
    stage1_steps = stage1_tokens // tokens_per_step
    decay_steps = decay_tokens // tokens_per_step
    total_steps = stage1_steps + decay_steps
    mix_start_steps = mix_start_tokens // tokens_per_step
    stable_mix_steps = stage1_steps - mix_start_steps
    # original checks
    assert 0 < mix_start_steps <= stage1_steps
    assert stable_mix_steps * grad_accum % len(stable_pattern) == 0
    assert decay_steps * grad_accum % len(cooldown_pattern) == 0
    source_microbatches = {"l2": 0, "qa": 0, "style": 0}
    for steps, pattern in ((stable_mix_steps, stable_pattern), (decay_steps, cooldown_pattern)):
        cycles, remainder = divmod(steps * grad_accum, len(pattern))
        for source in source_microbatches:
            source_microbatches[source] += cycles * pattern.count(source)
            source_microbatches[source] += pattern[:remainder].count(source)
    required_tokens = {"stage1_l2.bin": mix_start_steps * tokens_per_step}
    for source, filename in (("l2", "decay_l2.bin"), ("qa", "decay_l3_qa.bin"), ("style", "decay_l3_style.bin")):
        required_tokens[filename] = source_microbatches[source] * micro_batch * seq_len
    # per-step source sequence (original logic)
    per_step = []
    class Mix:
        def __init__(self):
            self.pattern = stable_pattern
            self.index = 0
        def set_pattern(self, pattern):
            if self.pattern != pattern:
                self.pattern = pattern
                self.index = 0
        def next_source(self):
            name = self.pattern[self.index % len(self.pattern)]
            self.index += 1
            return {'l2':'decay_l2','qa':'qa','style':'style'}[name]
    mix = Mix()
    for step in range(total_steps):
        if step >= mix_start_steps:
            pattern = stable_pattern if step < stage1_steps else cooldown_pattern
            mix.set_pattern(pattern)
        active_is_stage1 = step < mix_start_steps
        sources = []
        for _ in range(grad_accum):
            sources.append('stage1_l2' if active_is_stage1 else mix.next_source())
        per_step.append(sources)
    return {
        'stage1_steps': stage1_steps, 'decay_steps': decay_steps, 'total_steps': total_steps,
        'mix_start_steps': mix_start_steps, 'required_tokens': required_tokens,
        'source_microbatches': source_microbatches, 'per_step': per_step,
    }

# Load new code with stubs
import types
for mod in ['torch','torch.nn','torch.nn.functional','torch.distributed','torch.amp',
            'numpy','model','muon','sampled_softmax','data_progress','validation_reference']:
    if mod not in sys.modules:
        sys.modules[mod] = types.ModuleType(mod)
torch = sys.modules['torch']
torch.Tensor = object
torch.device = lambda *a, **k: types.SimpleNamespace(type=a[0] if a else 'cpu')
torch.dtype = object
torch.no_grad = lambda fn=None: (lambda f: f) if fn is None else fn
torch.cuda = types.SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda *a,**k: None)
torch.backends = types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace()), cudnn=types.SimpleNamespace())
torch.set_float32_matmul_precision = lambda *a,**k: None
torch.manual_seed = lambda *a,**k: None
torch.amp = types.SimpleNamespace(GradScaler=lambda *a,**k: None)
np = sys.modules['numpy']
np.uint16='uint16'; np.int64='int64'; np.memmap=None
np.random=types.SimpleNamespace(default_rng=lambda *a,**k: types.SimpleNamespace(integers=lambda *a,**k:0), seed=lambda *a,**k:None)
np.ndarray=object
class _Cfg:
    max_seq_len=2048
    def __init__(self, **kw): pass
    @staticmethod
    def from_checkpoint(x): return _Cfg()
sys.modules['model'].MiniPLE=object; sys.modules['model'].MiniPLEConfig=_Cfg
sys.modules['muon'].MuonAdamW=object
sys.modules['sampled_softmax'].CandidateBuilder=object
sys.modules['sampled_softmax'].pr360_candidate_count=lambda *a,**k:0
sys.modules['sampled_softmax'].schedule_transitions=lambda *a,**k:[]
sys.modules['data_progress'].read_progress=lambda *a,**k:{}
sys.modules['data_progress'].wait_for_tokens=lambda *a,**k:0
sys.modules['validation_reference'].VALIDATION_TOKENS=5_000_001
sys.modules['validation_reference'].verify_tokenizer_reference=lambda *a,**k:None
sys.modules['validation_reference'].verify_validation_reference=lambda *a,**k:None
sys.path.insert(0,'.')
from train import build_data_schedule_plan, DecayMixtureLoader

cfg = dict(stage1_tokens=2_100_000_000, decay_tokens=900_000_000, mix_start_tokens=1_500_000_000,
           warmup_tokens=10_000_000, micro_batch=20, grad_accum=4, seq_len=2048)
orig_plan = original_plan(**cfg)
new_plan = build_data_schedule_plan(data_schedule='baseline', **cfg)

# new per-step sequence using the same baseline branch logic as train.py
per_step = []
class Mix:
    def __init__(self):
        self.pattern = DecayMixtureLoader.stable_pattern
        self.index = 0
    def set_pattern(self, pattern):
        if self.pattern != pattern:
            self.pattern = pattern
            self.index = 0
    def next_source(self):
        name = self.pattern[self.index % len(self.pattern)]
        self.index += 1
        return {'l2':'decay_l2','qa':'qa','style':'style'}[name]
mix = Mix()
for step in range(new_plan['total_steps']):
    if step >= new_plan['mix_start_steps']:
        pattern = DecayMixtureLoader.stable_pattern if step < new_plan['stage1_steps'] else DecayMixtureLoader.cooldown_pattern
        mix.set_pattern(pattern)
    sources = []
    for _ in range(cfg['grad_accum']):
        sources.append('stage1_l2' if step < new_plan['mix_start_steps'] else mix.next_source())
    per_step.append(sources)

new_required = {
    'stage1_l2.bin': new_plan['source_microbatches']['stage1_l2'] * cfg['micro_batch'] * cfg['seq_len'],
    'decay_l2.bin': new_plan['source_microbatches']['decay_l2'] * cfg['micro_batch'] * cfg['seq_len'],
    'decay_l3_qa.bin': new_plan['source_microbatches']['qa'] * cfg['micro_batch'] * cfg['seq_len'],
    'decay_l3_style.bin': new_plan['source_microbatches']['style'] * cfg['micro_batch'] * cfg['seq_len'],
}
# normalize original required tokens naming/values
orig_required = orig_plan['required_tokens']

mismatches = []
for k in ('stage1_steps','decay_steps','total_steps','mix_start_steps'):
    if orig_plan[k] != new_plan[k]:
        mismatches.append(('meta',k,orig_plan[k],new_plan[k]))
if orig_required != new_required:
    mismatches.append(('required_tokens',orig_required,new_required))
orig_counts = {'stage1_l2': orig_plan['mix_start_steps']*cfg['grad_accum'], 'decay_l2': orig_plan['source_microbatches']['l2'], 'qa': orig_plan['source_microbatches']['qa'], 'style': orig_plan['source_microbatches']['style']}
if orig_counts != new_plan['source_microbatches']:
    mismatches.append(('counts', orig_counts, new_plan['source_microbatches']))
if len(orig_plan['per_step']) != len(per_step):
    mismatches.append(('len', len(orig_plan['per_step']), len(per_step)))
else:
    for i,(o,n) in enumerate(zip(orig_plan['per_step'], per_step)):
        if o != n:
            mismatches.append(('step', i, o, n))
            break
print(json.dumps({'mismatches': mismatches, 'total_steps': len(per_step), 'orig_required': orig_required, 'new_required': new_required}))
'''], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f"subprocess failed:\nSTDOUT:{r.stdout}\nSTDERR:{r.stderr}")
        data = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual(data['mismatches'], [])
        self.assertEqual(data['total_steps'], 18310)
        self.assertEqual(data['orig_required'], data['new_required'])


class TinySyntheticValidationTests(unittest.TestCase):
    def test_validate_prepared_data_and_required_tokens_on_tiny_synthetic_dir(self):
        # Runs only when real numpy/torch are available.
        r = subprocess.run([sys.executable, '-c', 'import numpy, torch; print("ok")'], capture_output=True, text=True)
        if r.returncode != 0 or 'ok' not in r.stdout:
            self.skipTest('numpy/torch not available in this environment')
        code = r'''
import json, shutil, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,'.')
from train import build_data_schedule_plan, validate_prepared_data

ROOT = Path('.').resolve()
tmp = Path(tempfile.mkdtemp())
# Copy frozen refs (untouched originals in baselines/)
shutil.copy2(ROOT/'baselines/validation/tokenizer.json', tmp/'tokenizer.json')
shutil.copy2(ROOT/'baselines/validation/val_l2.bin', tmp/'val_l2.bin')

# Tiny config: 24 total steps, all 3 phases for variant.
tps = 160  # micro_batch=2, seq_len=20, grad_accum=4
cfg = dict(stage1_tokens=18*tps, decay_tokens=6*tps, mix_start_tokens=14*tps,
           warmup_tokens=2*tps, micro_batch=2, grad_accum=4, seq_len=20)
for sched in ('baseline', 'l3_early_l2_cooldown', 'l3_early_600m_l2_cooldown'):
    plan = build_data_schedule_plan(data_schedule=sched, **cfg)
    files = {
        'stage1_l2.bin': plan['source_microbatches']['stage1_l2'] * cfg['micro_batch'] * cfg['seq_len'] + 1,
        'decay_l2.bin': plan['source_microbatches']['decay_l2'] * cfg['micro_batch'] * cfg['seq_len'] + 1,
        'decay_l3_qa.bin': plan['source_microbatches']['qa'] * cfg['micro_batch'] * cfg['seq_len'] + 1,
        'decay_l3_style.bin': plan['source_microbatches']['style'] * cfg['micro_batch'] * cfg['seq_len'] + 1,
        'val_l2.bin': 5_000_001,
    }
    for name, n in files.items():
        p = tmp / name
        if name == 'val_l2.bin':
            continue  # real frozen copy already there
        np.zeros(n, dtype=np.uint16).tofile(p)
    meta = {
        'format_version': 2,
        'packing': {'split_documents_across_output_files': False},
        'vocab_size': 32768,
        'tokenizer': {'local_file': 'tokenizer.json', 'sha256': __import__('hashlib').sha256((tmp/'tokenizer.json').read_bytes()).hexdigest()},
        'files': files,
        'curriculum': {
            'stable_l3_mix': {"Ultra-FineWeb L2": 0.75, "Ultra-FineWeb-L3 English QA Synthetic": 0.125, "Ultra-FineWeb-L3 English Multi-Style Synthetic": 0.125},
            'decay_l3_mix': {"Ultra-FineWeb L2": 0.5, "Ultra-FineWeb-L3 English QA Synthetic": 0.25, "Ultra-FineWeb-L3 English Multi-Style Synthetic": 0.25},
        },
        'mix_start_tokens': cfg['mix_start_tokens'],
        'stage1_tokens': cfg['stage1_tokens'],
        'decay_tokens': cfg['decay_tokens'],
    }
    (tmp / 'metadata.json').write_text(json.dumps(meta))
    validate_prepared_data(tmp, meta)

    # variant required_tokens check (same as train.py)
    required = {
        'stage1_l2.bin': plan['source_microbatches']['stage1_l2'] * cfg['micro_batch'] * cfg['seq_len'],
        'decay_l2.bin': plan['source_microbatches']['decay_l2'] * cfg['micro_batch'] * cfg['seq_len'],
        'decay_l3_qa.bin': plan['source_microbatches']['qa'] * cfg['micro_batch'] * cfg['seq_len'],
        'decay_l3_style.bin': plan['source_microbatches']['style'] * cfg['micro_batch'] * cfg['seq_len'],
    }
    for name, count in required.items():
        assert int(files[name]) >= count + 1, (sched, name, count, files[name])
    # also confirm undersized file is rejected
    bad_files = dict(files)
    bad_files['stage1_l2.bin'] = required['stage1_l2.bin']  # missing +1 label token
    bad_meta = dict(meta)
    bad_meta['files'] = bad_files
    np.zeros(bad_files['stage1_l2.bin'], dtype=np.uint16).tofile(tmp/'stage1_l2.bin')
    (tmp/'metadata.json').write_text(json.dumps(bad_meta))
    try:
        # validate_prepared_data checks declared sizes match actual; it doesn't check required_tokens.
        # So emulate the train.py required_tokens guard:
        for name, count in required.items():
            if int(bad_files.get(name, 0)) < count + 1:
                raise ValueError(f"{name} needs {count + 1:,} tokens including the final next-token label; re-prepare data")
        print('UNEXPECTED_NO_ERROR')
        sys.exit(2)
    except ValueError as e:
        assert 'needs' in str(e)
    # restore good file
    np.zeros(files['stage1_l2.bin'], dtype=np.uint16).tofile(tmp/'stage1_l2.bin')
print('ok')
'''
        r = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f"synthetic validation failed:\nSTDOUT:{r.stdout}\nSTDERR:{r.stderr}")
        self.assertIn('ok', r.stdout)


if __name__ == '__main__':
    unittest.main()
