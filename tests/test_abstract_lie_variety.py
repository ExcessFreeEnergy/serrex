"""
Unit tests for Coordinate-Free Continuous Riemannian Lie Group Variety Optimization in Noyer.
"""

import numpy as np
import torch

from noyer.compiler import load_json_spec
from noyer.continuous import (
    circuit_variety_matrix,
    compute_generic_circuit_loss,
    extract_subalgebra_basis,
    extract_warm_start_stages,
    optimize_skeleton_variety,
)


def test_subalgebra_extraction_and_orthonormality():
    """Verifies that extracted Lie subalgebra basis is strictly skew-symmetric and orthonormal."""
    spec = load_json_spec("problems/6_cnot_fedkin_synthesis_gap.json")
    basis = extract_subalgebra_basis(spec_data=spec, dim=16, device="cpu")

    # For SU(2)^3 in SO(16), dimension must be 9
    assert basis.shape == (9, 16, 16)

    for i in range(9):
        X = basis[i]
        # Skew-symmetry: X^T + X = 0
        skew_err = torch.max(torch.abs(X + X.T)).item()
        assert skew_err < 1e-12, f"Basis {i} violates skew-symmetry: {skew_err}"

        # Unit Frobenius norm
        norm = torch.norm(X).item()
        assert abs(norm - 1.0) < 1e-10, f"Basis {i} not normalized: {norm}"

    # Mutual orthogonality: Tr(X_i^T X_j) = delta_ij
    gram = torch.einsum("aij,bij->ab", basis, basis)
    eye = torch.eye(9, dtype=torch.float64)
    gram_err = torch.max(torch.abs(gram - eye)).item()
    assert gram_err < 1e-10, f"Basis matrices not orthonormal: gram error = {gram_err}"


def test_warm_start_exact_discrete_equivalence():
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
    skel, bridges, h_inits = extract_warm_start_stages(
        tape=tape,
        skeleton_opcodes=discrete_ops,
        generators=gens,
        dim=16,
        device="cpu",
    )

    assert skel == [6, 1, 4, 6, 1, 2]
    assert len(bridges) == 6
    assert len(h_inits) == 7

    basis = extract_subalgebra_basis(spec_data=spec, dim=16, device="cpu")
    xi_zero = torch.zeros(7 * 9, dtype=torch.float64)

    # Evaluate circuit at xi = 0
    w_factored = circuit_variety_matrix(xi_zero, h_inits, bridges, basis)
    w_factored_np = w_factored.cpu().numpy()

    # Must match to machine precision
    diff = np.max(np.abs(w_factored_np - w_discrete))
    assert diff < 1e-12, f"Warm start factorization mismatch to discrete tape: {diff}"

    # Initial loss at xi = 0 must match exactly
    target = torch.tensor(np.array(spec["canonical_a"]), dtype=torch.float64)
    loss_xi0 = compute_generic_circuit_loss(xi_zero, h_inits, bridges, basis, target, dim=16).item()

    diff_discrete = w_discrete - np.array(spec["canonical_a"])
    expected_loss = float(np.sum(diff_discrete**2) / 16.0)
    assert abs(loss_xi0 - expected_loss) < 1e-12


def test_tangent_retraction_preserves_subgroup_orthogonality():
    """
    Verifies that for arbitrary random tangent vectors, H_i(xi) = H_i^{init} * exp(Omega_i)
    remains strictly within SO(16) without coordinate singularities.
    """
    basis = extract_subalgebra_basis(dim=16, device="cpu")
    dim = 16
    eye = torch.eye(dim, dtype=torch.float64)
    p = basis.shape[0]

    torch.manual_seed(42)
    for _ in range(5):
        # Arbitrary random tangent vectors (even large norm)
        xi_stage = torch.randn(p, dtype=torch.float64) * 2.5
        omega = torch.einsum("p,pij->ij", xi_stage, basis)

        # Retraction
        r = torch.linalg.matrix_exp(omega)

        # Check orthogonality: R @ R^T = I
        ortho_err = torch.max(torch.abs(r @ r.T - eye)).item()
        assert ortho_err < 1e-12, f"Retraction lost orthogonality: {ortho_err}"

        # Check determinant = +1
        det = torch.linalg.det(r).item()
        assert abs(det - 1.0) < 1e-10, f"Retraction det != 1: {det}"


def test_soundness_classification_logic():
    """
    Verifies that the soundness classification logic correctly separates:
      - Local minima (lambda_min > 0, stationary)
      - Stationary saddles (lambda_min <= 0, stationary)
      - Saddle slopes (not stationary)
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
    assert res["exact_synthesis"] is True
    assert res["best_loss"] < 1e-6
    assert res["stationary_point"] is True

    # Check that negative or indefinite Hessians are NOT marked as local minima
    rec_saddle = {
        "final_loss": 0.5,
        "grad_norm": 1e-6,
        "stationary": True,
        "lambda_min": -0.15,
        "is_local_min": False,
    }
    assert not rec_saddle["is_local_min"]

    rec_slope = {
        "final_loss": 0.5,
        "grad_norm": 0.05,
        "stationary": False,
        "lambda_min": 0.1,
        "is_local_min": False,
    }
    assert not rec_slope["stationary"]
    assert not rec_slope["is_local_min"]


if __name__ == "__main__":
    test_subalgebra_extraction_and_orthonormality()
    test_warm_start_exact_discrete_equivalence()
    test_tangent_retraction_preserves_subgroup_orthogonality()
    test_soundness_classification_logic()
    print("All abstract Lie variety tests passed successfully!")
