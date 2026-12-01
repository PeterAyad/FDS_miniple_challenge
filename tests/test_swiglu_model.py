"""CPU correctness checks for the SwiGLU MLP modification."""
import json
import sys
from pathlib import Path
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import MiniPLE, MiniPLEConfig, ReLU2MLP, SwiGLUMLP
from muon import MuonAdamW


class SwiGLUModelTests(unittest.TestCase):
    def test_default_config_matches_baseline_parameter_count(self):
        swiglu_cfg = MiniPLEConfig()
        self.assertEqual(swiglu_cfg.mlp_type, "swiglu")
        self.assertEqual(swiglu_cfg.d_ff, 2_048)

        swiglu_model = MiniPLE(swiglu_cfg)
        relu2_model = MiniPLE(MiniPLEConfig(mlp_type="relu2", d_ff=3_072))
        self.assertEqual(swiglu_model.num_parameters(), 146_496_016)
        self.assertEqual(relu2_model.num_parameters(), 146_496_016)

    def test_checkpoint_config_backward_compatibility(self):
        legacy = MiniPLEConfig.from_checkpoint({"architecture_version": 2, "d_ff": 3_072})
        self.assertEqual(legacy.mlp_type, "relu2")
        self.assertEqual(legacy.d_ff, 3_072)

        current = MiniPLEConfig.from_checkpoint(
            {"architecture_version": 2, "d_ff": 2_048, "mlp_type": "swiglu"}
        )
        self.assertEqual(current.mlp_type, "swiglu")
        self.assertEqual(current.d_ff, 2_048)

        with self.assertRaises(ValueError):
            MiniPLEConfig(mlp_type="invalid").validate()

    def test_legacy_baseline_config_builds_matching_relu2_model(self):
        report = json.loads((ROOT / "baselines/3b/checkpoint_report.json").read_text())
        cfg = MiniPLEConfig.from_checkpoint(report["model_config"])
        self.assertEqual(cfg.mlp_type, "relu2")
        self.assertEqual(cfg.d_ff, 3_072)
        model = MiniPLE(cfg)
        self.assertTrue(all(isinstance(block.mlp, ReLU2MLP) for block in model.blocks))
        self.assertEqual(model.num_parameters(), 146_496_016)

    def test_swiglu_causality_gradients_and_muon_grouping(self):
        torch.manual_seed(1337)
        cfg = MiniPLEConfig(
            vocab_size=32,
            max_seq_len=16,
            n_layers=2,
            d_model=16,
            d_ff=32,
            mlp_type="swiglu",
            n_heads=2,
            n_kv_heads=1,
            head_dim=8,
            local_window=4,
            attention_pattern="GL",
            ple_dim=4,
            attn_backend="sdpa",
            loss_backend="chunked",
        )
        model = MiniPLE(cfg)
        for block in model.blocks:
            self.assertIsInstance(block.mlp, SwiGLUMLP)
            self.assertTrue(torch.equal(block.mlp.fc2.weight, torch.zeros_like(block.mlp.fc2.weight)))

        # Causality: changing future tokens must not alter earlier logits.
        x1 = torch.randint(0, cfg.vocab_size, (2, 10))
        x2 = x1.clone()
        x2[:, 6:] = (x2[:, 6:] + 1) % cfg.vocab_size
        model.eval()
        with torch.no_grad():
            logits1 = model(x1)["logits"]
            logits2 = model(x2)["logits"]
        self.assertTrue(torch.allclose(logits1[:, :6], logits2[:, :6], atol=1e-6))

        # Optimizer grouping, backward gradients, and state_dict round-trip.
        model.train()
        opt = MuonAdamW(
            model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95)
        )
        muon_names = set(opt.param_groups[0]["param_names"])
        self.assertIn("blocks.0.mlp.gate_proj.weight", muon_names)
        self.assertIn("blocks.0.mlp.up_proj.weight", muon_names)
        self.assertIn("blocks.0.mlp.fc2.weight", muon_names)

        targets = torch.randint(0, cfg.vocab_size, (2, 10))
        loss = model(x1, targets)
        loss.backward()
        for block in model.blocks:
            self.assertIsNotNone(block.mlp.fc2.weight.grad)
            self.assertGreater(block.mlp.fc2.weight.grad.abs().sum().item(), 0.0)
            # First step has fc2=0, so gate_proj/up_proj grads are 0 on step 0; step once and verify step 1.
        opt.step()
        opt.zero_grad(set_to_none=True)

        loss2 = model(x1, targets)
        loss2.backward()
        for block in model.blocks:
            self.assertGreater(block.mlp.gate_proj.weight.grad.abs().sum().item(), 0.0)
            self.assertGreater(block.mlp.up_proj.weight.grad.abs().sum().item(), 0.0)
            self.assertGreater(block.mlp.fc2.weight.grad.abs().sum().item(), 0.0)

        saved = opt.state_dict()
        opt2 = MuonAdamW(
            model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95)
        )
        opt2.load_state_dict(saved)


if __name__ == "__main__":
    unittest.main()
