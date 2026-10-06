"""
Unit tests for Topological Quotient Variety Enumeration, Skeleton Bridge Constraints,
and Impossibility Refutation Certification.
"""

import tempfile
import unittest
from pathlib import Path

import torch

from serrex.compiler import load_json_spec
from serrex.cuda_env import SerrexCudaVecEnv
from serrex.quotient import (
    build_bridge_commutation_table,
    build_cnot_commutation_table,
    canonical_representative,
    certify_topological_variety_bounds,
    enumerate_topological_cnot_quotient,
    enumerate_topological_quotient,
    export_analytical_refutation_certificate,
    get_commutation_class,
    get_default_fredkin_stabilizer_map,
    get_target_stabilizer_map,
    has_adjacent_annihilation,
)


class TestTopologicalQuotient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec_path = Path("problems/6_cnot_fedkin_synthesis_gap.json")
        cls.fredkin_spec = load_json_spec(cls.spec_path)

    def test_cnot_commutation_table(self):
        gens = self.fredkin_spec["generators"]
        commute_pairs = build_cnot_commutation_table(gens, num_cnot_opcodes=6)
        commute_pairs_bridge = build_bridge_commutation_table(
            gens, skeleton_opcodes=[1, 2, 3, 4, 5, 6]
        )
        self.assertEqual(commute_pairs, commute_pairs_bridge)

        # In 3-qubit CNOTs:
        # G_1 (0->1) commutes with G_4 (2->1) and G_5 (0->2)
        self.assertIn((1, 4), commute_pairs)
        self.assertIn((4, 1), commute_pairs)
        self.assertIn((1, 5), commute_pairs)
        self.assertIn((5, 1), commute_pairs)

        # G_2 (1->0) commutes with G_3 (1->2) and G_6 (2->0)
        self.assertIn((2, 3), commute_pairs)
        self.assertIn((2, 6), commute_pairs)

        # G_1 and G_2 do NOT commute
        self.assertNotIn((1, 2), commute_pairs)
        self.assertNotIn((2, 1), commute_pairs)

        # Exactly 12 directed pairs (6 symmetric pairs) commute
        self.assertEqual(len(commute_pairs), 12)

    def test_commutation_class_and_canonical_representative(self):
        commute_pairs = {
            (1, 4),
            (4, 1),
            (1, 5),
            (5, 1),
            (2, 3),
            (3, 2),
            (2, 6),
            (6, 2),
            (3, 5),
            (5, 3),
            (4, 6),
            (6, 4),
        }
        stab_map = get_target_stabilizer_map(self.fredkin_spec)
        self.assertEqual(stab_map, get_default_fredkin_stabilizer_map())

        # G_1 and G_4 commute, so (1, 4, 2) and (4, 1, 2) are in the same commutation class
        c_class = get_commutation_class((1, 4, 2), commute_pairs)
        self.assertIn((4, 1, 2), c_class)
        self.assertIn((1, 4, 2), c_class)

        # Canonical representative chooses lexicographical minimum
        canon_a = canonical_representative((1, 4, 2), commute_pairs, stab_map)
        canon_b = canonical_representative((4, 1, 2), commute_pairs, stab_map)
        self.assertEqual(canon_a, canon_b)

        # Under stabilizer swap pi: 1<->5, 2<->6, 3<->4
        # (1, 2) and (5, 6) must map to the same canonical representative
        canon_12 = canonical_representative((1, 2), commute_pairs, stab_map)
        canon_56 = canonical_representative((5, 6), commute_pairs, stab_map)
        self.assertEqual(canon_12, canon_56)

    def test_annihilation_detection(self):
        commute_pairs = {(1, 4), (4, 1)}

        # (1, 4, 1) collapses via commutation to (4, 1, 1) -> (4,)
        self.assertTrue(has_adjacent_annihilation((1, 4, 1), commute_pairs))

        # (1, 2, 1) does NOT collapse because G_1 and G_2 do not commute
        self.assertFalse(has_adjacent_annihilation((1, 2, 1), commute_pairs))

    def test_topological_quotient_counts(self):
        commute_pairs = {
            (1, 4),
            (4, 1),
            (1, 5),
            (5, 1),
            (2, 3),
            (3, 2),
            (2, 6),
            (6, 2),
            (3, 5),
            (5, 3),
            (4, 6),
            (6, 4),
        }
        stab_map = get_target_stabilizer_map(self.fredkin_spec)

        # Exhaustive non-repeating classes = 3,727
        all_classes = enumerate_topological_quotient(
            k=6,
            skeleton_opcodes=[1, 2, 3, 4, 5, 6],
            commute_pairs=commute_pairs,
            stabilizer_map=stab_map,
            prune_annihilations=False,
        )
        self.assertEqual(len(all_classes), 3727)

        # Backward compatibility alias test
        all_classes_cnot = enumerate_topological_cnot_quotient(
            k=6,
            num_cnot_opcodes=6,
            commute_pairs=commute_pairs,
            stabilizer_map=stab_map,
            prune_annihilations=False,
        )
        self.assertEqual(len(all_classes_cnot), 3727)

        # Irreducible classes (pruning words that collapse to <= 4 CNOTs) = 2,341
        irred_classes = enumerate_topological_quotient(
            k=6,
            skeleton_opcodes=[1, 2, 3, 4, 5, 6],
            commute_pairs=commute_pairs,
            stabilizer_map=stab_map,
            prune_annihilations=True,
        )
        self.assertEqual(len(irred_classes), 2341)

    def test_cuda_env_bridge_constraints(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        # Instantiate environment with max_skeleton_bridges = 3
        env = SerrexCudaVecEnv(
            num_envs=32,
            spec_data=self.fredkin_spec,
            device="cuda",
            max_skeleton_bridges=3,
            bridge_penalty=0.05,
        )
        env.reset()
        self.assertEqual(env.max_skeleton_bridges, 3)
        self.assertEqual(int(env.bridge_counts.sum().item()), 0)

        # Step with bridge action (G_1 is opcode 1) 3 times: should be alive
        for _ in range(3):
            actions = torch.ones(32, device="cuda", dtype=torch.long)
            _obs, _rew, _term, _win = env.step(actions)

        self.assertTrue((env.bridge_counts == 3).all().item())

        # 4th bridge action: exceeds max_skeleton_bridges (3) -> all envs must terminate/truncate
        actions = torch.ones(32, device="cuda", dtype=torch.long)
        _obs, _rew, term, _win = env.step(actions)
        self.assertTrue((term == 1.0).all().item())

    def test_certify_topological_variety_bounds_subset(self):
        # Test on k=2 CNOTs with 2 workers to verify end-to-end pipeline
        report = certify_topological_variety_bounds(
            problem_source=self.fredkin_spec,
            budget=2,
            num_starts=2,
            max_iter=20,
            num_workers=2,
            prune_annihilations=False,
            compute_hessian_on_best=True,
        )

        self.assertEqual(report["cnot_budget"], 2)
        self.assertGreater(report["total_topological_classes"], 0)
        self.assertGreater(report["global_min_loss"], 0.05)
        self.assertTrue(report["refutation_certified"])

        # Test certificate export
        with tempfile.TemporaryDirectory() as tmp_dir:
            cert_file = Path(tmp_dir) / "test_refutation_cert.json"
            out_path = export_analytical_refutation_certificate(report, cert_file)
            self.assertTrue(out_path.exists())
            cert_data = load_json_spec(out_path)
            self.assertEqual(cert_data["certificate_type"], "ANALYTICAL_LIE_VARIETY_REFUTATION")
            self.assertTrue(cert_data["refutation_certified"])


if __name__ == "__main__":
    unittest.main()
