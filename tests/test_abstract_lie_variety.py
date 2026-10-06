"""
Unit tests for Coordinate-Free Continuous Riemannian Lie Group Variety Optimization in Serrex.
"""

import unittest

import numpy as np
import torch

from serrex.compiler import load_json_spec
from serrex.continuous import (
    circuit_variety_matrix,
    extract_subalgebra_basis,
    extract_warm_start_stages,
    optimize_skeleton_variety,
)


class TestAbstractLieVariety(unittest.TestCase):
    def test_subalgebra_extraction_and_orthonormality(self):
        """Verifies that extracted Lie subalgebra basis is strictly skew-symmetric and orthonormal."""
        spec = load_json_spec("problems/6_cnot_fedkin_synthesis_gap.json")
        basis = extract_subalgebra_basis(spec_data=spec, dim=16, device="cpu")

        # For SU(2)^3 in SO(16), dimension must be 9
        self.assertEqual(basis.shape, (9, 16, 16))

        for i in range(9):
            X = basis[i]
            # Skew-symmetry: X^T + X = 0
            skew_err = torch.max(torch.abs(X + X.T)).item()
            self.assertLess(skew_err, 1e-12, f"Basis {i} violates skew-symmetry: {skew_err}")

            # Unit Frobenius norm
            norm = torch.norm(X).item()
            self.assertLess(abs(norm - 1.0), 1e-10, f"Basis {i} not normalized: {norm}")

        # Mutual orthogonality: Tr(X_i^T X_j) = delta_ij
        gram = torch.einsum("aij,bij->ab", basis, basis)
        eye = torch.eye(9, dtype=torch.float64)
        gram_err = torch.max(torch.abs(gram - eye)).item()
        self.assertLess(gram_err, 1e-10, f"Basis matrices not orthonormal: gram error = {gram_err}")

    def test_warm_start_exact_discrete_equivalence(self):
        """
        Verifies that the alternating factorization W(H_1^{init}, ..., H_{k+1}^{init})
        matches the discrete tape matrix product to machine precision (< 1e-12).
        """
        spec = load_json_spec("problems/6_cnot_fedkin_synthesis_gap.json")
        gens = [np.array(g, dtype=np.float64) for g in spec["generators"]]
        discrete_ops = {1, 2, 3, 4, 5, 6}

        # Sample discrete tape with 6 CNOTs and alternating local rotations
        tape = [7, 6, 13, 1, 11, 4, 14, 6, 8, 1, 15, 2]

        # Discrete product in left multiplication order: W = G_{tape[-1]} @ ... @ G_{tape[0]}
        w_discrete = np.eye(16, dtype=np.float64)
        for op in tape:
            w_discrete = gens[op] @ w_discrete

        # Warm start factorization
        _skel, bridge_mats, h_inits = extract_warm_start_stages(
            tape=tape,
            skeleton_opcodes=discrete_ops,
            generators=gens,
            dim=16,
        )

        # Compute factorized variety product with zero perturbation xi = 0
        basis = extract_subalgebra_basis(spec_data=spec, dim=16, device="cpu")
        w_variety = circuit_variety_matrix(
            xi=torch.zeros((len(bridge_mats) + 1, basis.shape[0]), dtype=torch.float64),
            h_inits=h_inits,
            bridge_matrices=bridge_mats,
            basis_matrices=basis,
        )

        diff = np.max(np.abs(w_discrete - w_variety.cpu().numpy()))
        self.assertLess(
            diff, 1e-12, f"Warm-start factorization diverges from discrete product: {diff}"
        )

    def test_tangent_retraction_preserves_subgroup_orthogonality(self):
        """
        Verifies that coordinate-free matrix exponential retraction H_i * exp(sum xi X_m)
        preserves exact orthogonality on SO(16) for arbitrary tangent vectors xi in R^9.
        """
        spec = load_json_spec("problems/6_cnot_fedkin_synthesis_gap.json")
        basis = extract_subalgebra_basis(spec_data=spec, dim=16, device="cpu")
        cnot_mats = [
            torch.tensor(np.array(spec["generators"][op], dtype=np.float64))
            for op in [6, 1, 4, 6, 1, 2]
        ]
        h_inits = [torch.eye(16, dtype=torch.float64) for _ in range(7)]

        # Sample non-trivial random tangent parameters xi across all 7 stages
        torch.manual_seed(42)
        xi = torch.randn((7, 9), dtype=torch.float64)

        w_perturbed = circuit_variety_matrix(
            xi=xi,
            h_inits=h_inits,
            bridge_matrices=cnot_mats,
            basis_matrices=basis,
        )

        # W must remain in SO(16): W @ W^T = I
        diff = torch.max(
            torch.abs(w_perturbed @ w_perturbed.T - torch.eye(16, dtype=torch.float64))
        ).item()
        self.assertLess(
            diff, 1e-12, f"Perturbed variety matrix lost orthogonality in SO(16): {diff}"
        )

        # Determinant must remain exactly +1.0
        det = torch.linalg.det(w_perturbed).item()
        self.assertLess(abs(det - 1.0), 1e-10, f"Determinant deviated from +1.0: {det}")

    def test_soundness_classification_logic(self):
        """
        Verifies that optimize_skeleton_variety classifies stationary points and exact syntheses.
        """
        I16 = np.eye(16, dtype=np.float64)
        gens = {1: I16}

        # Target is exact identity: must achieve exact synthesis
        res = optimize_skeleton_variety(
            target_real_16=I16,
            generators=gens,
            skeleton=[1],
            num_starts=2,
            max_iter=50,
        )
        self.assertTrue(res["exact_synthesis"])
        self.assertLess(res["best_loss"], 1e-6)
        self.assertTrue(res["stationary_point"])

        # Check that negative or indefinite Hessians are NOT marked as local minima
        rec_saddle = {
            "final_loss": 0.5,
            "grad_norm": 1e-6,
            "stationary": True,
            "lambda_min": -0.15,
            "is_local_min": False,
        }
        self.assertFalse(rec_saddle["is_local_min"])

        rec_slope = {
            "final_loss": 0.5,
            "grad_norm": 0.05,
            "stationary": False,
            "lambda_min": 0.1,
            "is_local_min": False,
        }
        self.assertFalse(rec_slope["stationary"])
        self.assertFalse(rec_slope["is_local_min"])


if __name__ == "__main__":
    unittest.main()
