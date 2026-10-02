"""
Unit Tests for Rigorous 3-Verdict Mathematical Proof Taxonomy:
Verifies that:
1. True invariant obstructions (determinant mismatch, non-solvable Lie algebra) return REFUTATION_CERTIFIED.
2. Heuristic discrete 2-hop stalls (attractors) without invariant obstructions return UNRESOLVED (STAGNATION_AT_LOCAL_SADDLE) and NEVER claim mathematical impossibility.
3. Machine-zero trajectories return SOLVED (CERTIFICATE_VERIFIED).
4. Continuous Riemannian manifold optimizer correctly evaluates parameterized CNOT circuit varieties and Hessian eigenvalues.
"""

import numpy as np
import torch

from noyer.continuous import (
    complex_su8_to_real_so16,
    euler_zyz_su2,
    local_unitary_su8,
    optimize_skeleton_variety,
)
from noyer.verifier import (
    verify_certificate,
    verify_counterexample_obstruction,
)


def test_true_determinant_invariant_obstruction():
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
    assert report["refuted"] is True
    assert report["verdict"] == "REFUTATION_CERTIFIED"
    assert report["obstruction_type"] == "DETERMINANT_INVARIANT_MISMATCH"
    assert "det(S_0)" in report["proof_lines"][0]


def test_discrete_attractor_without_invariant_returns_unresolved():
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
    assert report["refuted"] is False
    assert report["solved"] is False
    assert report["verdict"] == "UNRESOLVED"
    assert report["status"] == "STAGNATION_AT_LOCAL_SADDLE"
    assert abs(report["best_loss"] - 0.42283392) < 1e-6
    assert "380/380 neighbors non-descending" in report["saddle_stability"]
    assert "stalled at local saddle" in report["note"]
    assert report["obstruction_type"] == "NONE"


def test_solved_certificate():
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
    assert report["solved"] is True
    assert report["terminal_loss"] < 1e-6


def test_continuous_euler_su2_unitary():
    """Euler ZYZ parameterization must strictly preserve SU(2) unitarity."""
    torch.manual_seed(123)
    for _ in range(5):
        alpha, beta, gamma = torch.randn(3, dtype=torch.float64)
        u = euler_zyz_su2(alpha, beta, gamma)
        # Check U @ U^\dagger = I_2
        diff = u @ u.conj().T - torch.eye(2, dtype=torch.complex128)
        assert torch.max(torch.abs(diff)).item() < 1e-12
        # Check det(U) = 1
        det = torch.linalg.det(u)
        assert abs(det.item() - 1.0) < 1e-12


def test_continuous_local_su8_and_so16():
    """Local SU(2)^3 unitary embedded into SO(16) must be strictly orthogonal in SO(16)."""
    angles = torch.randn(9, dtype=torch.float64)
    v_complex = local_unitary_su8(angles)
    assert v_complex.shape == (8, 8)
    diff_su8 = v_complex @ v_complex.conj().T - torch.eye(8, dtype=torch.complex128)
    assert torch.max(torch.abs(diff_su8)).item() < 1e-12

    v_real = complex_su8_to_real_so16(v_complex)
    assert v_real.shape == (16, 16)
    diff_so16 = v_real @ v_real.T - torch.eye(16, dtype=torch.float64)
    assert torch.max(torch.abs(diff_so16)).item() < 1e-12
    det_so16 = torch.linalg.det(v_real).item()
    assert abs(det_so16 - 1.0) < 1e-10


def test_continuous_variety_optimization():
    """Continuous optimizer must find exact zero on realizable target and verify Hessian."""
    I16 = np.eye(16, dtype=np.float64)
    gens = {1: I16}

    res = optimize_skeleton_variety(I16, gens, [1], num_starts=2, max_iter=100)
    assert res["exact_synthesis"] is True
    assert res["best_loss"] < 1e-8
    assert res["stationary_point"] is True
    # Hessian eigenvalue at local minimum must be non-negative
    assert res["hessian_min_eigenvalue"] >= -1e-6


if __name__ == "__main__":
    test_true_determinant_invariant_obstruction()
    test_discrete_attractor_without_invariant_returns_unresolved()
    test_solved_certificate()
    test_continuous_euler_su2_unitary()
    test_continuous_local_su8_and_so16()
    test_continuous_variety_optimization()
    print("All refutation taxonomy tests passed successfully!")
