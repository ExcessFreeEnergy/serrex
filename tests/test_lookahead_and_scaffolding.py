"""
Unit tests for Deterministic 1-Step Lookahead and Reverse Scaffolding Curriculum.
Verifies scale-invariant log-ratio candidate deltas, lookahead bypass, and the g2048.h
certificate isolation guard preventing false certificates on scaffolded sub-problems.
"""

import unittest
from pathlib import Path

import torch

from noyer.cuda_env import NoyerCudaVecEnv
from noyer.env_bridge import NoyerVecEnv


class TestLookaheadAndScaffolding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bin_path = "build/problems/putnam_1986_b6.bin"
        if not Path(bin_path).exists():
            from noyer.compiler import compile_problem_spec

            compile_problem_spec("problems/putnam_1986_b6.json", build_dir="build")
        cls.bin_path = bin_path

    def test_cuda_lookahead_features_scale_invariance(self):
        """Verify candidate afterstate lookahead produces stable [-10, 10] log deltas."""
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA not available")

        num_envs = 64
        env = NoyerCudaVecEnv(
            num_envs=num_envs,
            bin_path=self.bin_path,
            enable_lookahead=True,
        )
        obs = env.reset()

        # Telemetry is at 3 * block_size, lookahead deltas are at 3 * block_size + 10 : 3 * block_size + 25
        telem_idx = 3 * env.block_size
        cand_deltas = obs[:, telem_idx + 10 : telem_idx + 25]
        self.assertEqual(cand_deltas.shape, (num_envs, 15))
        self.assertTrue(torch.isfinite(cand_deltas).all())
        # Check dynamic range is bounded within [-10, 10]
        self.assertTrue((cand_deltas >= -10.0).all())
        self.assertTrue((cand_deltas <= 10.0).all())

    def test_g2048_scaffolding_guard_isolation(self):
        """
        Verify the g2048.h Guard: Scaffolding episodes can NEVER trigger problem solved,
        set win_buf, or emit a certificate report.
        """
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA not available")

        num_envs = 64
        # Set 100% scaffolding
        env = NoyerCudaVecEnv(
            num_envs=num_envs,
            bin_path=self.bin_path,
            scaffolding_ratio=1.0,
            enable_lookahead=True,
        )
        env.reset()
        self.assertTrue(env.is_scaffolding.all())

        # Artificially set all matrices to exact target ground state (loss = 0.0)
        env.mat_a.copy_(env.target_mask.unsqueeze(0).expand(num_envs, -1, -1))
        env.mat_b.copy_(env.target_mask.unsqueeze(0).expand(num_envs, -1, -1))

        actions = torch.zeros(num_envs, device=env.device, dtype=torch.long)
        _obs, _rew, _term, any_win = env.step(actions)

        # Scaffolding episodes get reward, but MUST NOT win or emit winning tape!
        self.assertEqual(any_win, 0)
        self.assertEqual(int(env.win_buf.sum().item()), 0)
        self.assertIsNone(env.winning_tape)

    def test_c_vec_env_scaffolding_abi(self):
        """Verify C vector environment correctly accepts scaffolding_ratio via ctypes ABI."""
        num_envs = 32
        vec = NoyerVecEnv(
            num_envs=num_envs,
            bin_path=self.bin_path,
            num_threads=2,
            enable_archive=False,
            scaffolding_ratio=0.5,
        )
        self.assertEqual(vec.scaffolding_ratio, 0.5)
        obs = vec.reset()
        self.assertEqual(obs.shape[0], num_envs)

        # Step 3 times
        actions = torch.zeros(num_envs, dtype=torch.long)
        for _ in range(3):
            next_obs, rew, _term, _win = vec.step(actions)
            self.assertEqual(next_obs.shape[0], num_envs)
            self.assertTrue(torch.isfinite(rew).all())

        vec.close()


if __name__ == "__main__":
    unittest.main()
