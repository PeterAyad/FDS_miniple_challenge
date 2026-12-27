"""CPU checks for the l2_only data schedule (Track D: pure-L2 data mixture)."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train


def make_args(**overrides):
    defaults = dict(
        data_dir=Path("unused"), out_dir=Path("unused"), validate_data_only=False,
        stage1_tokens=2_100_000_000, decay_tokens=900_000_000, mix_start_tokens=1_500_000_000,
        data_schedule="default", micro_batch=20, grad_accum=4, seq_len=2048,
        warmup_tokens=10_000_000, lr=6e-4, sampled_softmax="pr360",
        full_softmax_at_decay=True,
    )
    defaults.update(overrides)
    return type("Args", (), defaults)()


META = {"stage1_tokens": 2_100_000_000, "decay_tokens": 900_000_000,
        "mix_start_tokens": 1_500_000_000,
        "files": {"stage1_l2.bin": 1_500_000_001, "decay_l2.bin": 901_000_001,
                  "decay_l3_qa.bin": 301_000_001, "decay_l3_style.bin": 301_000_001},
        "curriculum": {
            "stable_l3_mix": {"Ultra-FineWeb L2": 0.75,
                              "Ultra-FineWeb-L3 English QA Synthetic": 0.125,
                              "Ultra-FineWeb-L3 English Multi-Style Synthetic": 0.125},
            "decay_l3_mix": {"Ultra-FineWeb L2": 0.5,
                             "Ultra-FineWeb-L3 English QA Synthetic": 0.25,
                             "Ultra-FineWeb-L3 English Multi-Style Synthetic": 0.25},
        }}


class ScheduleTests(unittest.TestCase):
    def test_default_schedule_is_unchanged(self):
        plan = train.compute_run_schedule(make_args(), META, "fp", 163_840)
        self.assertEqual(plan["stage1_steps"], 12_817)
        self.assertEqual(plan["decay_steps"], 5_493)
        self.assertEqual(plan["total_steps"], 18_310)
        self.assertEqual(plan["mix_start_steps"], 9_155)
        self.assertEqual(plan["total_scheduled_tokens"], 2_999_910_400)
        self.assertEqual(plan["required_tokens"], {
            "stage1_l2.bin": 1_499_955_200,
            "decay_l2.bin": 899_973_120,
            "decay_l3_qa.bin": 299_991_040,
            "decay_l3_style.bin": 299_991_040,
        })
        self.assertEqual(plan["schedule"]["data_schedule"], "default")
        self.assertEqual(plan["schedule"]["decay_data"], "l3_mix")

    def test_l2_only_schedule_uses_each_l2_stream_once(self):
        args = make_args(data_schedule="l2_only",
                         stage1_tokens=1_500_000_000, decay_tokens=900_000_000,
                         mix_start_tokens=1_500_000_000)
        plan = train.compute_run_schedule(args, META, "fp", 163_840)
        # The mix boundary moves to the end of stage 1; decay is pure L2.
        self.assertEqual(plan["mix_start_steps"], plan["stage1_steps"])
        self.assertEqual(plan["stage1_steps"], 9_155)
        self.assertEqual(plan["decay_steps"], 5_493)
        self.assertEqual(plan["total_steps"], 14_648)
        self.assertEqual(plan["total_scheduled_tokens"], 2_399_928_320)
        self.assertEqual(plan["required_tokens"], {
            "stage1_l2.bin": 1_499_955_200,
            "decay_l2.bin": 899_973_120,
        })
        self.assertNotIn("decay_l3_qa.bin", plan["required_tokens"])
        self.assertNotIn("decay_l3_style.bin", plan["required_tokens"])
        self.assertEqual(plan["schedule"]["data_schedule"], "l2_only")
        self.assertEqual(plan["schedule"]["decay_data"], "l2_only")
        self.assertEqual(plan["schedule"]["data_mix_patterns"],
                         {"stable": ("l2",), "cooldown": ("l2",)})

    def test_l2_only_rejects_short_files_without_wrap(self):
        meta = json.loads(json.dumps(META))
        meta["files"]["decay_l2.bin"] = 100  # far below the 899,973,121 required
        args = make_args(data_schedule="l2_only",
                         stage1_tokens=1_500_000_000, decay_tokens=900_000_000)
        with self.assertRaisesRegex(ValueError, "decay_l2.bin needs"):
            train.compute_run_schedule(args, meta, "fp", 163_840)

    def test_default_schedule_still_validates_mix_boundary(self):
        args = make_args(mix_start_tokens=2_200_000_000)  # beyond stage1_tokens
        with self.assertRaisesRegex(ValueError, "mix-start-tokens"):
            train.compute_run_schedule(args, META, "fp", 163_840)

    def test_warmup_must_finish_before_stage1_ends(self):
        args = make_args(data_schedule="l2_only", stage1_tokens=1_500_000_000,
                         decay_tokens=900_000_000, warmup_tokens=2_000_000_000)
        with self.assertRaisesRegex(ValueError, "Warmup"):
            train.compute_run_schedule(args, META, "fp", 163_840)


class L2OnlyEndToEndCPUTests(unittest.TestCase):
    """Tiny full main() run on CPU with a fake prepared dataset; no downloads."""

    def _make_data_dir(self, root: Path) -> Path:
        data = root / "data"
        data.mkdir()
        shutil.copy(ROOT / "baselines/validation/tokenizer.json", data / "tokenizer.json")
        shutil.copy(ROOT / "baselines/validation/val_l2.bin", data / "val_l2.bin")
        sizes = {"stage1_l2.bin": 200, "decay_l2.bin": 100,
                 "decay_l3_qa.bin": 64, "decay_l3_style.bin": 64}
        for name, count in sizes.items():
            np.arange(count, dtype=np.uint16).tofile(data / name)
        tok_sha = train.sha256_file(data / "tokenizer.json")
        (data / "metadata.json").write_text(json.dumps({
            "format_version": 2, "vocab_size": 32_768,
            "packing": {"split_documents_across_output_files": False},
            "tokenizer": {"local_file": "tokenizer.json", "sha256": tok_sha},
            "files": {"val_l2.bin": 5_000_001, **sizes},
            "stage1_tokens": 128, "decay_tokens": 64, "mix_start_tokens": 64,
        }))
        return data

    def test_tiny_l2_only_run_completes_and_saves_l2_checkpoint(self):
        import torch  # noqa: F401  (ensures the CPU stack is importable)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = self._make_data_dir(root)
            out = root / "run"
            argv = ["train.py", "--data-dir", str(data), "--out-dir", str(out),
                    "--data-schedule", "l2_only",
                    "--stage1-tokens", "128", "--decay-tokens", "64",
                    "--mix-start-tokens", "64", "--warmup-tokens", "32",
                    "--micro-batch", "1", "--grad-accum", "1", "--seq-len", "32",
                    "--eval-interval", "1000", "--eval-sequences", "4",
                    "--save-interval", "0", "--log-interval", "1",
                    "--attn", "sdpa", "--loss-backend", "chunked",
                    "--sampled-softmax", "off", "--device", "cpu", "--dtype", "fp32",
                    "--seed", "1337"]
            with patch.object(sys, "argv", argv):
                train.main()
            final = out / "final_l2_only.pt"
            self.assertTrue(final.exists())
            events = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual([e["event"] for e in events],
                             ["start", "train", "train", "train", "train", "train", "train",
                              "validation", "complete"])
            start = events[0]
            self.assertEqual(start["schedule"]["data_schedule"], "l2_only")
            self.assertEqual(start["schedule"]["total_steps"], 6)
            self.assertEqual(start["schedule"]["total_scheduled_tokens"], 192)
            stages = {e["stage"] for e in events if e["event"] == "train"}
            self.assertEqual(stages, {"stable-L2", "decay-L2"})
            self.assertEqual(events[-1]["checkpoint"], str(final))


if __name__ == "__main__":
    unittest.main()
