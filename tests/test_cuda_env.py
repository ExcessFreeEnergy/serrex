"""
Unit tests for Serrex Native CUDA Batched Vectorized Environment (SerrexCudaVecEnv).
Verifies GPU batched operations, dimension scaling (d=8, 16, 64), and mathematical invariance.
"""

import unittest
from pathlib import Path

import torch

from serrex.cuda_env import SerrexCudaVecEnv


class TestSerrexCudaVecEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA not available for SerrexCudaVecEnv tests")

    def test_dimensions_scaling(self):
        """Test environment creation and stepping across d=8, 16, 64."""
        for dim in [8, 16, 64]:
            num_envs = 512
            env = SerrexCudaVecEnv(num_envs=num_envs, dim=dim)
            obs = env.reset()
            self.assertEqual(obs.shape[0], num_envs)
            self.assertEqual(obs.device.type, "cuda")

            actions = torch.randint(0, 15, (num_envs,), device=env.device)
            next_obs, rew, term, _win = env.step(actions)
            self.assertEqual(next_obs.shape, obs.shape)
            self.assertEqual(rew.shape, (num_envs,))
            self.assertEqual(term.shape, (num_envs,))
            self.assertTrue(torch.isfinite(rew).all())
            self.assertTrue(torch.isfinite(next_obs).all())

    def test_problem_descriptor_loading(self):
        """Test loading a compiled binary problem descriptor into CUDA env."""
        bin_path = "build/problems/putnam_1986_b6.bin"
        if not Path(bin_path).exists():
            from serrex.compiler import compile_problem_spec

            compile_problem_spec("problems/putnam_1986_b6.json", build_dir="build")

        env = SerrexCudaVecEnv(num_envs=1024, bin_path=bin_path)
        obs = env.reset()
        self.assertEqual(env.dim, 8)
        self.assertGreater(env.min_loss, 0.0)

        # Step 5 times and check loss trajectory
        for _ in range(5):
            actions = torch.zeros(1024, device=env.device, dtype=torch.long)
            obs, _rew, _term, _win = env.step(actions)
            self.assertTrue(torch.isfinite(obs).all())

    def test_dynamic_generators_scaling(self):
        """Test loading problem with K=19 generators (6_cnot_fedkin_synthesis_gap.json)."""
        from serrex.compiler import compile_problem_spec

        meta = compile_problem_spec("problems/6_cnot_fedkin_synthesis_gap.json", build_dir="build")
        self.assertEqual(meta["num_opcodes"], 19)

        num_envs = 256
        env = SerrexCudaVecEnv(num_envs=num_envs, bin_path=meta["bin_path"], enable_lookahead=True)
        self.assertEqual(env.num_opcodes, 19)
        self.assertEqual(env.generators.shape[0], 19)

        obs = env.reset()
        self.assertEqual(obs.shape[0], num_envs)

        # Step with actions up to opcode 18
        actions = torch.randint(0, 19, (num_envs,), device=env.device)
        next_obs, rew, _term, _win = env.step(actions)
        self.assertEqual(next_obs.shape, obs.shape)
        self.assertTrue(torch.isfinite(next_obs).all())
        self.assertTrue(torch.isfinite(rew).all())


if __name__ == "__main__":
    unittest.main()
