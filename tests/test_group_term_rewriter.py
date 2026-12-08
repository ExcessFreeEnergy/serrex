"""
Unit and regression tests for Abstract Term Rewriting System (TRS) on Finitely Presented Groups.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from serrex.compiler import load_json_spec
from serrex.rewriter import GroupTermRewriter, discover_group_relations


def get_spec():
    spec_path = Path("problems/6_cnot_fedkin_synthesis_gap.json")
    if not spec_path.exists():
        raise FileNotFoundError(f"Problem spec '{spec_path}' not found")
    return load_json_spec(spec_path)


class TestGroupTermRewriter(unittest.TestCase):
    def test_relation_discovery(self):
        """Verifies compile-time relation discovery up to depth 3 without domain heuristics."""
        spec = get_spec()
        gens = [np.array(g, dtype=np.float64) for g in spec["generators"]]
        dim = int(spec["active_dim"])
        rel = discover_group_relations(gens, dim, max_order=16, discover_depth3=True)

        # 1. Orders
        orders = rel["orders"]
        # All 6 CNOTs (1..6) must be involutions (order 2)
        for cnot_op in range(1, 7):
            self.assertEqual(
                orders.get(cnot_op),
                2,
                f"CNOT opcode {cnot_op} should have order 2, got {orders.get(cnot_op)}",
            )

        # 2. Inverses
        inverses = rel["inverses"]
        eye = np.eye(dim, dtype=np.float64)
        for op, inv_op in inverses.items():
            self.assertLess(np.max(np.abs(gens[inv_op] @ gens[op] - eye)), 1e-6)

        # 3. Commutators
        comm = rel["commutators"]
        self.assertGreater(len(comm), 0)
        for a, b in comm:
            self.assertGreater(a, b)
            self.assertLess(np.max(np.abs(gens[a] @ gens[b] - gens[b] @ gens[a])), 1e-6)

        # 4. Depth-3 Coxeter / Braid relations
        braids = rel["braids"]
        self.assertGreater(len(braids), 0, "Should discover braid relations among CNOTs")
        for a, b in braids:
            self.assertGreater(a, b)
            prod_aba = gens[a] @ gens[b] @ gens[a]
            prod_bab = gens[b] @ gens[a] @ gens[b]
            self.assertLess(np.max(np.abs(prod_aba - prod_bab)), 1e-6)

    def test_canonicalize_word(self):
        """Tests confluent word reduction passes: inverses, order modding, bubbling, and braids."""
        spec = get_spec()
        rewriter = GroupTermRewriter.from_spec(spec)

        # Inverses cancellation
        w_inv = [1, 1]  # CNOT^2 = I
        self.assertEqual(rewriter.canonicalize_word(w_inv), [])

        # Order modding: 3 CNOTs -> 1 CNOT
        w_cnot3 = [5, 5, 5]
        self.assertEqual(rewriter.canonicalize_word(w_cnot3), [5])

        # Identity removal
        w_id = [0, 2, 0, 4, 0]
        self.assertEqual(rewriter.canonicalize_word(w_id), [2, 4])

        # Commutation bubbling (lexicographical sorting of commuting generators)
        if rewriter.commutators:
            a, b = next(iter(rewriter.commutators))
            self.assertGreater(a, b)
            self.assertEqual(rewriter.canonicalize_word([a, b]), [b, a])

        # Braid rewrite
        if rewriter.braids:
            a, b = next(iter(rewriter.braids))
            self.assertGreater(a, b)
            # [a, b, a] should be rewritten to [b, a, b]
            self.assertEqual(rewriter.canonicalize_word([a, b, a]), [b, a, b])

    def test_numerical_cluster_collapse(self):
        """
        Tests resolution of the multi-token identity trap:
        An 16-token loop of continuous gates (T^16 = I) between two CNOTs must collapse to epsilon,
        causing the two CNOTs to collide and annihilate.
        """
        spec = get_spec()
        rewriter = GroupTermRewriter.from_spec(spec)

        # 16 T gates [7] * 16 = I in SO(16)
        loop_16 = [7] * 16
        self.assertEqual(rewriter.canonicalize_word(loop_16), [])

        # Place an identity-equivalent continuous cluster between identical CNOTs:
        # Word: G_1 . (T^16) . G_1
        word = [1] + [7] * 16 + [1]
        reduced = rewriter.propagate_gauge_and_reduce(
            word, discrete_skeleton_opcodes=[1, 2, 3, 4, 5, 6]
        )
        self.assertEqual(reduced, [], f"Expected complete bridge annihilation, got {reduced}")

    def test_gauge_propagation_bridge_annihilation(self):
        """
        Tests sliding a commuting continuous rotation past a discrete bridge
        to trigger bridge collision: G_1 . G_8 . G_1 -> G_8.
        """
        spec = get_spec()
        rewriter = GroupTermRewriter.from_spec(spec)

        word = [1, 8, 1]
        reduced = rewriter.propagate_gauge_and_reduce(
            word, discrete_skeleton_opcodes=[1, 2, 3, 4, 5, 6]
        )
        self.assertTrue(rewriter.verify_matrix_equivalence(word, reduced))
        skel = rewriter.extract_irreducible_skeleton(
            reduced, discrete_skeleton_opcodes=[1, 2, 3, 4, 5, 6]
        )

        gens = rewriter.gens
        if np.max(np.abs(gens[1] @ gens[8] - gens[8] @ gens[1])) < 1e-6:
            self.assertEqual(len(skel), 0, f"Expected 0 CNOT bridges, got {skel}")
            self.assertEqual(reduced, [8])

    def test_swarm_trajectory_pruning(self):
        """
        Verifies that GroupTermRewriter prunes the actual 138-op swarm trajectory,
        eliminates Brownian diffusion bloat, and preserves exact mathematical matrix equivalence.
        """
        spec = get_spec()
        cert_path = Path("build/certs/fredkin_6cnot_synthesis_gap_dim16_certificate.json")
        if not cert_path.exists():
            return

        with open(cert_path) as f:
            cert_data = json.load(f)

        raw_tape = cert_data.get("certificate_word", [])
        if not raw_tape:
            return

        rewriter = GroupTermRewriter.from_spec(spec)
        discrete_ops = spec.get("discrete_skeleton_opcodes", [1, 2, 3, 4, 5, 6])

        canonical = rewriter.propagate_gauge_and_reduce(
            raw_tape, discrete_skeleton_opcodes=discrete_ops
        )
        skel = rewriter.extract_irreducible_skeleton(
            canonical, discrete_skeleton_opcodes=discrete_ops
        )

        self.assertLess(
            len(canonical),
            len(raw_tape),
            f"Canonical len {len(canonical)} should be < raw len {len(raw_tape)}",
        )
        raw_cnot = [x for x in raw_tape if x in discrete_ops]
        self.assertLess(
            len(skel),
            len(raw_cnot),
            f"Reduced skeleton {len(skel)} should be < raw {len(raw_cnot)}",
        )
        self.assertTrue(
            rewriter.verify_matrix_equivalence(raw_tape, canonical, tol=1e-5),
            "Matrix equivalence violated!",
        )

    def test_large_dim_generator_relation_discovery_no_oom(self):
        """Regression test ensuring d=64, N=49 relation discovery stays bounded in RAM."""
        spec_path = Path("problems/borel_solvable_flag_dim64.json")
        if not spec_path.exists():
            return
        spec = load_json_spec(spec_path)
        rewriter = GroupTermRewriter.from_spec(spec)
        self.assertEqual(rewriter.dim, 64)
        self.assertEqual(len(rewriter.gens), 49)
        self.assertGreater(len(rewriter.inverses), 40)
        self.assertGreater(len(rewriter.commutators), 100)


if __name__ == "__main__":
    unittest.main()
