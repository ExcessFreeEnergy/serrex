"""
Integration benchmark test verifying high-throughput throughput (>= 1,000,000 SPS)
with 16,384 vectorized environments on CUDA backend.
"""

import unittest

import torch

from noyer.compiler import compile_problem_spec, load_json_spec
from noyer.solver import solve_instance


class TestHighThroughput16k(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA not available for 16k high-throughput test")

    def test_16k_envs_surpasses_1m_sps(self):
        """Validates that 16,384 vectorized environments achieve at least 1,000,000 SPS."""
        spec_path = "problems/6_cnot_fedkin_synthesis_gap.json"
        meta = compile_problem_spec(spec_path, build_dir="build")
        spec_data = load_json_spec(spec_path)

        res = solve_instance(
            bin_path=meta["bin_path"],
            spec_data=spec_data,
            num_envs=16384,
            horizon=32,
            total_timesteps=2097152,
            backend="cuda",
            quiet=True,
        )

        sps = res.get("sps", 0.0)
        self.assertGreaterEqual(
            sps,
            1_000_000,
            f"Throughput {sps:,.1f} SPS fell short of the 1,000,000 SPS target.",
        )


if __name__ == "__main__":
    unittest.main()
