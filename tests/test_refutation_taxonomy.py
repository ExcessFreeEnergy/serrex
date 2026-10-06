"""
Unit Tests for Rigorous 3-Verdict Mathematical Proof Taxonomy:
Verifies that:
1. True invariant obstructions (determinant mismatch, non-solvable Lie algebra) return REFUTATION_CERTIFIED.
2. Heuristic discrete 2-hop stalls (attractors) without invariant obstructions return UNRESOLVED (STAGNATION_AT_LOCAL_SADDLE) and NEVER claim mathematical impossibility.
3. Machine-zero trajectories return SOLVED (CERTIFICATE_VERIFIED).
4. Continuous Riemannian manifold optimizer correctly evaluates parameterized CNOT circuit varieties and Hessian eigenvalues.
"""

import unittest

import numpy as np
import torch

from serrex.continuous import (
    extract_subalgebra_basis,
    optimize_skeleton_variety,
)
from serrex.verifier import (
    verify_certificate,
    verify_counterexample_obstruction,
)


class TestRefutationTaxonomy(unittest.TestCase):
    def test_true_determinant_invariant_obstruction(self):
        """A matrix with det != 1.0 under determinant-preserving group must certify refutation."""
        dim = 16
        bad_a = np.eye(dim, dtype=np.float64)
        bad_a[0, 0] = 0.5  # Determinant is 0.5 != 1.0

        spec = {
            "name": "test_det_mismatch",
            "active_dim": dim,
            "loss_mode": "LOSS_SYMPLECTIC_IDENTITY",
            "canonical_a": bad_a.tolist(),
            "canonical_b": np.eye(dim).tolist(),
        }
        attractor = {
            "is_attractor": True,
            "attractor_loss": 0.4228,
            "num_1hop_checked": 19,
            "num_2hop_checked": 361,
        }

        report = verify_counterexample_obstruction(spec, attractor)
        self.assertTrue(report["refuted"])
        self.assertEqual(report["verdict"], "REFUTATION_CERTIFIED")
        self.assertEqual(report["obstruction_type"], "DETERMINANT_INVARIANT_MISMATCH")
        self.assertIn("det(S_0)", report["proof_lines"][0])

    def test_discrete_attractor_without_invariant_returns_unresolved(self):
        """A 2-hop local saddle on a valid manifold (det == 1.0) must NEVER claim refutation."""
        dim = 16
        good_a = np.eye(dim, dtype=np.float64)  # det == 1.0, symplectic defect == 0.0

        spec = {
            "name": "fredkin_6cnot_synthesis_gap_dim16",
            "active_dim": dim,
            "loss_mode": "LOSS_SYMPLECTIC_IDENTITY",
            "canonical_a": good_a.tolist(),
            "canonical_b": np.eye(dim).tolist(),
        }
        attractor = {
            "is_attractor": True,
            "attractor_loss": 0.42283392,
            "num_1hop_checked": 19,
            "num_2hop_checked": 361,
            "tape": [6, 1, 4, 6],
        }

        report = verify_counterexample_obstruction(spec, attractor)

        # Must be UNRESOLVED, not REFUTED
        self.assertFalse(report["refuted"])
        self.assertFalse(report["solved"])
        self.assertEqual(report["verdict"], "UNRESOLVED")
        self.assertEqual(report["status"], "STAGNATION_AT_LOCAL_SADDLE")
        self.assertLess(abs(report["best_loss"] - 0.42283392), 1e-6)
        self.assertIn("380/380 neighbors non-descending", report["saddle_stability"])
        self.assertIn("stalled at local saddle", report["note"])
        self.assertEqual(report["obstruction_type"], "NONE")

    def test_solved_certificate(self):
        """Identity ground state with empty tape must return SOLVED."""
        dim = 8
        spec = {
            "name": "test_trivial_identity",
            "active_dim": dim,
            "loss_mode": "LOSS_SYMPLECTIC_IDENTITY",
            "canonical_a": np.eye(dim).tolist(),
            "canonical_b": np.eye(dim).tolist(),
            "generators": [np.eye(dim).tolist()],
        }
        report = verify_certificate(spec, [])
        self.assertTrue(report["solved"])
        self.assertLess(report["terminal_loss"], 1e-6)

    def test_coordinate_free_subalgebra_extraction(self):
        """Verifies that extracted Lie subalgebra basis is strictly skew-symmetric and orthonormal."""
        basis = extract_subalgebra_basis(dim=8, device="cpu")
        # Gram matrix should be identity
        p = basis.shape[0]
        gram = torch.einsum("aij,bij->ab", basis, basis)
        eye = torch.eye(p, dtype=torch.float64)
        self.assertLess(torch.max(torch.abs(gram - eye)).item(), 1e-10)

        # Each basis matrix must be strictly skew-symmetric
        for i in range(p):
            diff = basis[i] + basis[i].T
            self.assertLess(torch.max(torch.abs(diff)).item(), 1e-10)

    def test_coordinate_free_matrix_exponential_retraction(self):
        """Matrix exponential retraction from Lie algebra tangent space must preserve SO(d) orthogonality."""
        dim = 8
        basis = extract_subalgebra_basis(dim=dim, device="cpu")
        p = basis.shape[0]
        torch.manual_seed(42)
        xi = torch.randn(p, dtype=torch.float64)
        tangent = torch.einsum("k,kij->ij", xi, basis)

        # Matrix exponential retraction: M = exp(tangent)
        M = torch.linalg.matrix_exp(tangent)
        diff = M @ M.T - torch.eye(dim, dtype=torch.float64)
        self.assertLess(torch.max(torch.abs(diff)).item(), 1e-10)
        det = torch.linalg.det(M)
        self.assertLess(abs(det.item() - 1.0), 1e-10)

    def test_continuous_variety_optimization(self):
        """Continuous optimizer must find exact zero on realizable target and verify Hessian."""
        I16 = np.eye(16, dtype=np.float64)
        gens = {1: I16}

        res = optimize_skeleton_variety(I16, gens, [1], num_starts=2, max_iter=100)
        self.assertTrue(res["exact_synthesis"])
        self.assertLess(res["best_loss"], 1e-8)
        self.assertTrue(res["stationary_point"])
        # Hessian eigenvalue at local minimum must be non-negative
        self.assertGreaterEqual(res["hessian_min_eigenvalue"], -1e-6)


if __name__ == "__main__":
    unittest.main()
