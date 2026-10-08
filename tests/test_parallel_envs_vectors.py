"""
Unit and Integration Tests for Parallel Environments & Transition Vectors.
Verifies:
1. Multi-environment parallel Cayley graph search swarms (E concurrent environments).
2. Dynamic VRAM auto-scaling (scaling E and B to maximize GPU SM utilization).
3. Ultra-high-throughput transition vector endomorphism representation (TRANSFORM_DISCRETE_VECTOR).
4. Loss mode evaluation across pairwise synchronizing, image defect, and discrete Hamming defect.
5. Certified trajectory reconstruction and winning environment ID telemetry.
"""

import unittest

import torch

from serrex.cayley_search import CayleySearchSwarm
from serrex.compiler import (
    ALGEBRA_MONOID,
    LOSS_DISCRETE_HAMMING,
    LOSS_IMAGE_DEFECT,
    TRANSFORM_DISCRETE_VECTOR,
    compile_problem_spec,
    load_json_spec,
)
from serrex.verifier import verify_certificate


class TestParallelEnvsVectors(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def test_multi_environment_search_putnam(self):
        """Verifies that CayleySearchSwarm executes with E=2 and E=4 parallel environments."""
        spec_path = "problems/putnam_1986_b6.json"
        compile_problem_spec(spec_path, build_dir="build")
        spec_data = load_json_spec(spec_path)

        for env_count in [2, 4]:
            swarm = CayleySearchSwarm(
                spec_data=spec_data,
                beam_width=1024,
                max_depth=10,
                device=self.device,
                num_envs=env_count,
            )
            solved, word, defect, meta = swarm.search(timeout=5.0)
            self.assertTrue(solved, f"Putnam 1986 B6 should be solved with E={env_count}")
            self.assertGreater(len(word), 0)
            self.assertEqual(meta["num_envs"], env_count)
            self.assertGreaterEqual(meta["winning_env_id"], 0)
            self.assertLess(meta["winning_env_id"], env_count)
            self.assertLess(defect, 1e-5)

    def test_dynamic_vram_auto_scaling(self):
        """Verifies that auto_scale dynamically adjusts (num_envs, beam_width)."""
        spec_path = "problems/putnam_1986_b6.json"
        spec_data = load_json_spec(spec_path)

        swarm = CayleySearchSwarm(
            spec_data=spec_data,
            beam_width=1024,
            max_depth=10,
            device=self.device,
            auto_scale=True,
        )
        solved, _, _, meta = swarm.search(timeout=5.0)
        self.assertTrue(solved)
        self.assertGreaterEqual(swarm.num_envs, 1)
        self.assertGreaterEqual(swarm.beam_width, 1024)
        self.assertEqual(meta["num_envs"], swarm.num_envs)

    def test_discrete_transition_vector_synchronizing(self):
        """Verifies transition vector kernel on synchronizing transformation semigroups."""
        dim = 4
        g0 = list(range(dim))
        g1 = [(i + 1) % dim for i in range(dim)]
        g2 = [0, 0, 2, 3]

        spec_data = {
            "name": "test_sync_dim4",
            "active_dim": dim,
            "algebra_type": "ALGEBRA_MONOID",
            "transform_type": "TRANSFORM_DISCRETE_VECTOR",
            "loss_mode": "LOSS_PAIRWISE_SYNCHRONIZING",
            "max_steps": 16,
            "target_rank": 1,
            "canonical_vector": list(range(dim)),
            "generator_vectors": [g0, g1, g2],
            "inverse_table": [0, 255, 255],
        }

        swarm = CayleySearchSwarm(
            spec_data=spec_data,
            beam_width=256,
            max_depth=16,
            device=self.device,
            num_envs=2,
        )
        solved, word, defect, meta = swarm.search(timeout=5.0)
        self.assertTrue(solved, "Synchronizing automaton should be solved to zero defect")
        self.assertEqual(defect, 0.0)
        self.assertGreater(len(word), 0)
        self.assertEqual(meta["num_envs"], 2)

        rep = verify_certificate(spec_data, word)
        self.assertTrue(rep["solved"])
        self.assertLess(rep["terminal_defect"], 1e-5)

    def test_discrete_transition_vector_image_defect(self):
        """Verifies transition vector kernel with LOSS_IMAGE_DEFECT (target rank reduction)."""
        dim = 8
        g0 = list(range(dim))
        g1 = [(i + 1) % dim for i in range(dim)]
        g2 = [0 if i == 1 else i for i in range(dim)]

        spec_data = {
            "name": "test_rank_reduction_dim8",
            "active_dim": dim,
            "algebra_type": ALGEBRA_MONOID,
            "transform_type": TRANSFORM_DISCRETE_VECTOR,
            "loss_mode": LOSS_IMAGE_DEFECT,
            "max_steps": 20,
            "target_rank": 4,
            "canonical_vector": list(range(dim)),
            "generator_vectors": [g0, g1, g2],
            "inverse_table": [0, 255, 255],
        }

        swarm = CayleySearchSwarm(
            spec_data=spec_data,
            beam_width=1024,
            max_depth=20,
            device=self.device,
            num_envs=2,
        )
        solved, word, defect, _ = swarm.search(timeout=5.0)
        self.assertTrue(solved)
        self.assertEqual(defect, 0.0)
        self.assertGreater(len(word), 0)

        rep = verify_certificate(spec_data, word)
        self.assertTrue(rep["solved"])
        self.assertLessEqual(rep["terminal_rank"], 4)

    def test_discrete_transition_vector_hamming(self):
        """Verifies transition vector kernel with LOSS_DISCRETE_HAMMING to target vector."""
        dim = 8
        g0 = list(range(dim))
        g1 = list(range(dim))
        g1[0], g1[1] = g1[1], g1[0]
        g2 = list(range(dim))
        g2[1], g2[2] = g2[2], g2[1]

        target = list(range(dim))
        target[0], target[2] = 2, 0

        spec_data = {
            "name": "test_hamming_perm_dim8",
            "active_dim": dim,
            "transform_type": TRANSFORM_DISCRETE_VECTOR,
            "loss_mode": LOSS_DISCRETE_HAMMING,
            "max_steps": 10,
            "canonical_vector": list(range(dim)),
            "target_vector": target,
            "generator_vectors": [g0, g1, g2],
            "inverse_table": [0, 1, 2],
        }

        swarm = CayleySearchSwarm(
            spec_data=spec_data,
            beam_width=256,
            max_depth=10,
            device=self.device,
            num_envs=1,
        )
        solved, word, defect, _ = swarm.search(timeout=5.0)
        self.assertTrue(solved, "Permutation word should reach target vector")
        self.assertEqual(defect, 0.0)
        self.assertGreater(len(word), 0)


if __name__ == "__main__":
    unittest.main()
