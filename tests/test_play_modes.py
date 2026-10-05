"""
Unit and Integration Tests for Playback Modes (Certificate Replay vs Neural Network Policy Rollout).
"""

import subprocess
import unittest
from pathlib import Path

from noyer.compiler import load_json_spec
from noyer.solver import rollout_policy


class TestPlayModes(unittest.TestCase):
    def setUp(self):
        self.putnam_spec = Path("problems/putnam_1986_b6.json")
        self.putnam_ckpt = Path(
            "build/checkpoints/putnam_1986_b6_symplectic_identity_dim8_policy.pt"
        )
        self.boolean_spec = Path("problems/boolean_and_logic_monoid_dim8.json")
        self.boolean_ckpt = Path("build/checkpoints/boolean_and_logic_monoid_dim8_policy.pt")

    def test_rollout_policy_direct(self):
        """Tests that rollout_policy executes neural network inference and returns actions and losses."""
        if not self.putnam_ckpt.exists() or not self.putnam_spec.exists():
            self.skipTest("Putnam 1986 B6 spec or checkpoint not available")

        spec_data = load_json_spec(self.putnam_spec)
        actions, losses, _solved = rollout_policy(
            spec_data=spec_data,
            checkpoint_path=self.putnam_ckpt,
            max_steps=10,
            greedy=True,
        )

        self.assertIsInstance(actions, list)
        self.assertIsInstance(losses, list)
        self.assertGreater(len(actions), 0)
        self.assertEqual(len(actions), len(losses) - 1)
        for act in actions:
            self.assertGreaterEqual(act, 0)
            self.assertLess(act, 15)

    def test_cli_play_mode_cert_smoke(self):
        """Tests 'noyer play <problem> --mode cert --smoke-test' runs cleanly."""
        if not self.putnam_spec.exists():
            self.skipTest("Putnam 1986 B6 problem spec not available")

        cmd = [
            "uv",
            "run",
            "noyer",
            "play",
            str(self.putnam_spec),
            "--mode",
            "cert",
            "--autoplay",
            "--smoke-test",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"CLI cert play failed: {res.stderr}\n{res.stdout}")
        self.assertIn("Smoke test passed cleanly", res.stdout + res.stderr)

    def test_cli_play_mode_policy_smoke(self):
        """Tests 'noyer play <problem> --mode policy --smoke-test' runs cleanly."""
        if not self.putnam_spec.exists() or not self.putnam_ckpt.exists():
            self.skipTest("Putnam 1986 B6 spec or checkpoint not available")

        cmd = [
            "uv",
            "run",
            "noyer",
            "play",
            str(self.putnam_spec),
            "--mode",
            "policy",
            "--autoplay",
            "--smoke-test",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"CLI policy play failed: {res.stderr}\n{res.stdout}")
        self.assertIn("Smoke test passed cleanly", res.stdout + res.stderr)


if __name__ == "__main__":
    unittest.main()
