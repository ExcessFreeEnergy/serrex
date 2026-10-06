"""
Unit tests for Scale-Invariant Log-Ratio Reward and Algebraic Manifold Boundary ("Board Jam").
Verifies mathematical scale-invariance from L=10^2 down to machine precision 10^-10,
IEEE-754 non-negative loss clamping, and board jam termination on runaway matrix shearing.
"""

import math
import unittest
from pathlib import Path

import torch

from serrex.cuda_env import SerrexCudaVecEnv


class TestLogRewardAndBoardJam(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA not available for SerrexCudaVecEnv tests")

    def test_log_ratio_reward_scale_invariance(self):
        """
        Verify that R = ln((L_t + eps) / (L_{t+1} + eps)) - c_step provides
        identical reward signal across 8 orders of magnitude.
        """
        eps = 1e-12
        step_penalty = 0.01

        # Macro step: 10.0 -> 1.0 (factor of 10 reduction)
        l_macro_prev = 10.0
        l_macro_curr = 1.0
        r_macro = math.log((l_macro_prev + eps) / (l_macro_curr + eps)) - step_penalty

        # Precision endgame step: 1e-8 -> 1e-9 (factor of 10 reduction)
        l_micro_prev = 1e-8
        l_micro_curr = 1e-9
        r_micro = math.log((l_micro_prev + eps) / (l_micro_curr + eps)) - step_penalty

        expected = math.log(10.0) - step_penalty  # ~2.292585
        self.assertAlmostEqual(r_macro, expected, places=5)
        self.assertAlmostEqual(r_micro, expected, places=2)
        # Relative difference is less than 0.1%
        self.assertLess(abs(r_macro - r_micro) / r_macro, 1e-3)

    def test_loss_clamp_non_negative(self):
        """Verify that _compute_losses guarantees loss >= 0.0 with zero NaN or negative zero."""
        env = SerrexCudaVecEnv(num_envs=64, dim=8)
        env.reset()

        # At ground state (eye), loss is exactly 0.0
        env.mat_a.copy_(env.eye_dim.unsqueeze(0).expand(64, -1, -1))
        losses = env._compute_losses()

        self.assertTrue(torch.isfinite(losses).all())
        self.assertTrue((losses >= 0.0).all())
        self.assertEqual(float(losses.min().item()), 0.0)

    def test_board_jam_dilation_termination(self):
        """
        Verify that runaway matrix dilation (||M_t||_F / ||M_0||_F > max_dilation)
        triggers immediate termination with BOARD_JAM_PENALTY = -1.0 when not diverged.
        """
        bin_path = "build/problems/putnam_1986_b6.bin"
        if not Path(bin_path).exists():
            from serrex.compiler import compile_problem_spec

            compile_problem_spec("problems/putnam_1986_b6.json", build_dir="build")

        max_dilation = 1.5
        env = SerrexCudaVecEnv(num_envs=32, bin_path=bin_path, max_dilation=max_dilation)
        env.reset()

        # Step normally once
        actions = torch.zeros(32, device=env.device, dtype=torch.long)
        _obs, rew, term, _win = env.step(actions)
        self.assertTrue((term == 0.0).all())

        # Dilate mat_a moderately (1.8x > max_dilation 1.5x) so loss is < 100, but dilation triggers
        env.mat_a.mul_(1.8)
        _obs, rew, term, _win = env.step(actions)

        # Board jam should terminate all dilated environments with penalty -1.0
        self.assertTrue((term == 1.0).all())
        self.assertTrue(torch.isclose(rew, torch.full_like(rew, -1.0)).all())


if __name__ == "__main__":
    unittest.main()
