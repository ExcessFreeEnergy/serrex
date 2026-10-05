"""
Unit and Integration Tests for Semigroup & Monoid (M_d(R)) Support in Noyer.
Verifies ABI alignment, compiler validation, term rewriting, continuous variety optimization,
pre-flight geodesic bounds, verifier replay, and C/CUDA environment parity.
"""

import math
import struct
import unittest
from pathlib import Path

import numpy as np
import torch

from noyer.compiler import (
    ALGEBRA_GROUP,
    ALGEBRA_MONOID,
    LOSS_TARGET_MATRIX,
    NO_INVERSE,
    compile_problem_spec,
    compute_idempotent_mask,
    serialize_problem,
    validate_algebra,
)
from noyer.continuous import circuit_variety_matrix
from noyer.cuda_env import NoyerCudaVecEnv
from noyer.preflight import preflight_check
from noyer.rewriter import MonoidTermRewriter
from noyer.verifier import verify_certificate


class TestSemigroupMonoidSupport(unittest.TestCase):
    def setUp(self):
        self.dim = 8
        self.I = np.eye(self.dim, dtype=np.float32)

        # Build test monoid generators
        self.P1 = np.diag([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]).astype(np.float32)
        self.P2 = np.diag([1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]).astype(np.float32)
        self.Ptrap = np.diag([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).astype(np.float32)

        self.S01 = self.I.copy()
        self.S01[0, 0] = 0.0
        self.S01[1, 1] = 0.0
        self.S01[0, 1] = 1.0
        self.S01[1, 0] = 1.0

        self.gens = [self.I, self.P1, self.P2, self.Ptrap, self.S01] + [
            self.I.copy() for _ in range(10)
        ]
        self.inv_table = [0, NO_INVERSE, NO_INVERSE, NO_INVERSE, 4] + [0] * 10

    def test_abi_layout_and_size(self):
        """Validates that ProblemDescriptor serializes to exactly 18,496 bytes and unpacks properly."""
        buf = serialize_problem(
            problem_id=999,
            dim=self.dim,
            transform_type=1,
            loss_mode=LOSS_TARGET_MATRIX,
            max_steps=32,
            benchmark_id=0,
            inv_table=self.inv_table,
            state_a=self.I,
            state_b=np.zeros((self.dim, self.dim), dtype=np.float32),
            target_mask=self.P1,
            gens=self.gens,
            base_norm=float(self.dim),
            is_instance=1,
            algebra_type=ALGEBRA_MONOID,
            target_rank=4,
            idempotent_mask=(1 << 1) | (1 << 2) | (1 << 3),
        )
        self.assertEqual(len(buf), 18496)
        self.assertEqual(len(buf) % 64, 0)

        # Unpack header with <I10BH
        (
            prob_id,
            dim,
            tt,
            lm,
            ms,
            n_ops,
            _bm_id,
            _is_inst,
            alg_type,
            tgt_rank,
            res0,
            idemp_mask,
        ) = struct.unpack_from("<I10BH", buf, 0)

        self.assertEqual(prob_id, 999)
        self.assertEqual(dim, 8)
        self.assertEqual(tt, 1)
        self.assertEqual(lm, LOSS_TARGET_MATRIX)
        self.assertEqual(ms, 32)
        self.assertEqual(n_ops, 15)
        self.assertEqual(alg_type, ALGEBRA_MONOID)
        self.assertEqual(tgt_rank, 4)
        self.assertEqual(res0, 0)
        self.assertEqual(idemp_mask, (1 << 1) | (1 << 2) | (1 << 3))

    def test_compiler_validation_and_idempotent_mask(self):
        """Validates that compiler allows singular generators in monoids and detects idempotents."""
        # In ALGEBRA_GROUP, singular generators raise an AssertionError
        with self.assertRaises(AssertionError):
            validate_algebra(self.dim, self.gens, self.inv_table, algebra_type=ALGEBRA_GROUP)

        # In ALGEBRA_MONOID, singular generators and NO_INVERSE are allowed
        validate_algebra(self.dim, self.gens, self.inv_table, algebra_type=ALGEBRA_MONOID)

        # Test automatic idempotent mask calculation
        mask = compute_idempotent_mask(self.gens, self.dim)
        # Generators 1, 2, 3 are idempotents P^2 = P
        self.assertTrue((mask >> 1) & 1)
        self.assertTrue((mask >> 2) & 1)
        self.assertTrue((mask >> 3) & 1)
        # Generator 4 is a transposition, not idempotent (S^2 = I != S)
        self.assertFalse((mask >> 4) & 1)

    def test_monoid_term_rewriter(self):
        """Verifies idempotent collapse, absorbing zero element, and NO_INVERSE guard."""
        Z = np.zeros((self.dim, self.dim), dtype=np.float32)
        gens_with_zero = self.gens[:5] + [Z] + [self.I.copy() for _ in range(9)]
        rewriter = MonoidTermRewriter(gens_with_zero, dim=self.dim)

        self.assertIn(1, rewriter.idempotents)
        self.assertIn(2, rewriter.idempotents)
        self.assertEqual(rewriter.zero_op, 5)

        # Idempotent collapse: [1, 1, 1] -> [1]
        self.assertEqual(rewriter.canonicalize_word([1, 1, 1]), [1])
        # Invertible involution: [4, 4] -> []
        self.assertEqual(rewriter.canonicalize_word([4, 4]), [])
        # Mixed: [1, 1, 4, 4] -> [1]
        self.assertEqual(rewriter.canonicalize_word([1, 1, 4, 4]), [1])
        # Pair reduction: P2 @ P1 = Ptrap, so [1, 1, 4, 4, 2, 2] -> [1, 2] -> [3]
        self.assertEqual(rewriter.canonicalize_word([1, 1, 4, 4, 2, 2]), [3])
        # Zero element absorption: any sequence containing zero collapses to [zero_op]
        self.assertEqual(rewriter.canonicalize_word([1, 4, 5, 2]), [5])

    def test_continuous_projector_variety_sequential_product(self):
        """Verifies strict sequential left-multiplication without assuming commutativity."""
        P_a = torch.tensor(self.P1, dtype=torch.float64)
        P_b = torch.tensor(self.P2, dtype=torch.float64)
        basis = torch.stack([P_a, P_b])

        # Test at large xi (sigmoid -> 1, M_m -> P_m)
        xi = torch.tensor([[10.0, 10.0]], dtype=torch.float64)
        eye = torch.eye(self.dim, dtype=torch.float64)
        res = circuit_variety_matrix(xi, [eye], [], basis, is_projector=True)

        expected = P_b @ (P_a @ eye)
        self.assertTrue(torch.allclose(res, expected, atol=1e-3))

    def test_preflight_frobenius_for_monoids(self):
        """Verifies preflight_check uses Frobenius metric and does not diverge on singular matrices."""
        spec = {
            "name": "test_monoid",
            "active_dim": 8,
            "algebra_type": "ALGEBRA_MONOID",
            "loss_mode": "LOSS_TARGET_MATRIX",
            "canonical_a": self.I.tolist(),
            "target_mask": self.P1.tolist(),
            "generators": [g.tolist() for g in self.gens],
        }
        report = preflight_check(spec, max_steps=32)
        self.assertEqual(report["status"], "PASS")
        self.assertFalse(report["is_group_element"])
        self.assertGreater(report["d_cartan"], 0.0)
        self.assertFalse(math.isinf(report["d_cartan"]))
        self.assertFalse(math.isnan(report["d_cartan"]))

    def test_verifier_certificate_replay_and_rank(self):
        """Verifies certificate trajectory replay against boolean_and_logic_monoid_dim8."""
        spec_path = "problems/boolean_and_logic_monoid_dim8.json"
        # Reachable word: [1, 5] (applies P1 then S01)
        word = [1, 5]
        report = verify_certificate(spec_path, word)
        self.assertTrue(report["solved"])
        self.assertLess(report["terminal_loss"], 1e-5)
        self.assertEqual(report["initial_rank"], 8)
        self.assertEqual(report["terminal_rank"], 4)
        self.assertEqual(len(report["trajectory"]), 2)
        self.assertEqual(report["trajectory"][0]["rank"], 4)
        self.assertEqual(report["trajectory"][1]["rank"], 4)

    def test_cuda_env_monoid_parity(self):
        """Verifies NoyerCudaVecEnv loads monoid problem and executes Option A trap penalty."""
        bin_path = "build/problems/boolean_and_logic_monoid_dim8.bin"
        if not Path(bin_path).exists():
            compile_problem_spec("problems/boolean_and_logic_monoid_dim8.json")

        env = NoyerCudaVecEnv(num_envs=4, device="cpu", bin_path=bin_path, enable_lookahead=False)
        _ = env.reset()
        self.assertEqual(env.algebra_type, ALGEBRA_MONOID)
        self.assertEqual(env.target_rank, 4)
        self.assertEqual(env.current_rank[0].item(), 8)

        # Invertible action 5 (Bit Swap)
        actions = torch.tensor([5, 5, 5, 5], dtype=torch.int64)
        _obs, _rewards, terminals, _truncs = env.step(actions)
        self.assertEqual(env.current_rank[0].item(), 8)
        self.assertFalse(terminals[0].item())

        # Safe singular action 1 (Pi_1, rank 4 == target_rank):
        # Combined with action 5 (G_5 @ G_1 == target), this reaches the target!
        actions = torch.tensor([1, 1, 1, 1], dtype=torch.int64)
        _obs, rewards, terminals, _truncs = env.step(actions)
        self.assertEqual(env.current_rank[0].item(), 4)
        self.assertTrue(terminals[0].item())  # Reached target matrix!
        self.assertGreater(rewards[0].item(), 90.0)  # Solve reward

        # Reset and test over-projecting trap action 4 (Pi_trap, rank 2 < 4)
        _ = env.reset()
        self.assertEqual(env.current_rank[0].item(), 8)
        actions = torch.tensor([4, 4, 4, 4], dtype=torch.int64)
        _obs, rewards, terminals, _truncs = env.step(actions)
        self.assertEqual(env.current_rank[0].item(), 2)
        self.assertTrue(terminals[0].item())  # Option A trap termination!
        self.assertLess(rewards[0].item(), -5.0)  # Option A penalty (-5.0 - deficit = -7.0f)


if __name__ == "__main__":
    unittest.main()
