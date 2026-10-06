"""
Integration benchmark test verifying high-throughput throughput (>= 1,000,000 SPS)
with 16,384 vectorized environments on CUDA backend.
"""

import time
import unittest

import torch

from serrex.compiler import compile_problem_spec
from serrex.cuda_env import SerrexCudaVecEnv


class TestHighThroughput16k(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA not available for 16k high-throughput test")

    def test_16k_envs_surpasses_1m_sps(self):
        """Validates that 16,384 vectorized environments achieve at least 1,000,000 SPS."""
        spec_path = "problems/6_cnot_fedkin_synthesis_gap.json"
        meta = compile_problem_spec(spec_path, build_dir="build")

        num_envs = 16384
        env = SerrexCudaVecEnv(num_envs=num_envs, bin_path=meta["bin_path"])
        env.reset()

        # Warmup
        actions = torch.zeros(num_envs, device=env.device, dtype=torch.long)
        for _ in range(5):
            env.step(actions)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        steps = 100
        for _ in range(steps):
            env.step(actions)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        sps = (num_envs * steps) / max(elapsed, 1e-6)

        self.assertGreaterEqual(
            sps,
            1_000_000,
            f"Throughput {sps:,.1f} SPS fell short of the 1,000,000 SPS target.",
        )


if __name__ == "__main__":
    unittest.main()
