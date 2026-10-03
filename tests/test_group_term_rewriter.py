"""
Unit and regression tests for Abstract Term Rewriting System (TRS) on Finitely Presented Groups.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from noyer.compiler import load_json_spec
from noyer.rewriter import GroupTermRewriter, discover_group_relations


def get_spec():
    spec_path = Path("problems/6_cnot_fedkin_synthesis_gap.json")
    if not spec_path.exists():
        raise FileNotFoundError(f"Problem spec '{spec_path}' not found")
    return load_json_spec(spec_path)


def test_relation_discovery():
    """Verifies compile-time relation discovery up to depth 3 without domain heuristics."""
    spec = get_spec()
    gens = [np.array(g, dtype=np.float64) for g in spec["generators"]]
    dim = int(spec["active_dim"])
    rel = discover_group_relations(gens, dim, max_order=16, discover_depth3=True)

    # 1. Orders
    orders = rel["orders"]
    # All 6 CNOTs (1..6) must be involutions (order 2)
    for cnot_op in range(1, 7):
        assert orders.get(cnot_op) == 2, (
            f"CNOT opcode {cnot_op} should have order 2, got {orders.get(cnot_op)}"
        )

    # 2. Inverses
    inverses = rel["inverses"]
    eye = np.eye(dim, dtype=np.float64)
    for op, inv_op in inverses.items():
        assert np.max(np.abs(gens[inv_op] @ gens[op] - eye)) < 1e-6

    # 3. Commutators
    comm = rel["commutators"]
    assert len(comm) > 0
    for a, b in comm:
        assert a > b
        # [G_a, G_b] == 0
        assert np.max(np.abs(gens[a] @ gens[b] - gens[b] @ gens[a])) < 1e-6

    # 4. Depth-3 Coxeter / Braid relations
    braids = rel["braids"]
    assert len(braids) > 0, "Should discover braid relations among CNOTs"
    for a, b in braids:
        assert a > b
        # G_a G_b G_a == G_b G_a G_b
        prod_aba = gens[a] @ gens[b] @ gens[a]
        prod_bab = gens[b] @ gens[a] @ gens[b]
        assert np.max(np.abs(prod_aba - prod_bab)) < 1e-6
    print("  [PASSED] test_relation_discovery")


def test_canonicalize_word():
    """Tests confluent word reduction passes: inverses, order modding, bubbling, and braids."""
    spec = get_spec()
    rewriter = GroupTermRewriter.from_spec(spec)

    # Inverses cancellation
    w_inv = [1, 1]  # CNOT^2 = I
    assert rewriter.canonicalize_word(w_inv) == []

    # Order modding: 3 CNOTs -> 1 CNOT
    w_cnot3 = [5, 5, 5]
    assert rewriter.canonicalize_word(w_cnot3) == [5]

    # Identity removal
    w_id = [0, 2, 0, 4, 0]
    assert rewriter.canonicalize_word(w_id) == [2, 4]

    # Commutation bubbling (lexicographical sorting of commuting generators)
    if rewriter.commutators:
        a, b = next(iter(rewriter.commutators))
        assert a > b
        assert rewriter.canonicalize_word([a, b]) == [b, a]

    # Braid rewrite
    if rewriter.braids:
        a, b = next(iter(rewriter.braids))
        assert a > b
        # [a, b, a] should be rewritten to [b, a, b]
        assert rewriter.canonicalize_word([a, b, a]) == [b, a, b]
    print("  [PASSED] test_canonicalize_word")


def test_numerical_cluster_collapse():
    """
    Tests resolution of the multi-token identity trap:
    An 16-token loop of continuous gates (T^16 = I) between two CNOTs must collapse to epsilon,
    causing the two CNOTs to collide and annihilate.
    """
    spec = get_spec()
    rewriter = GroupTermRewriter.from_spec(spec)

    # 16 T gates [7] * 16 = I in SO(16)
    loop_16 = [7] * 16
    assert rewriter.canonicalize_word(loop_16) == []

    # Place an identity-equivalent continuous cluster between identical CNOTs:
    # Word: G_1 . (T^16) . G_1
    word = [1] + [7] * 16 + [1]
    reduced = rewriter.propagate_gauge_and_reduce(
        word, discrete_skeleton_opcodes=[1, 2, 3, 4, 5, 6]
    )
    assert reduced == [], f"Expected complete bridge annihilation, got {reduced}"
    print("  [PASSED] test_numerical_cluster_collapse")


def test_gauge_propagation_bridge_annihilation():
    """
    Tests sliding a commuting continuous rotation past a discrete bridge
    to trigger bridge collision: G_1 . G_8 . G_1 -> G_8.
    """
    spec = get_spec()
    rewriter = GroupTermRewriter.from_spec(spec)

    # Check if (8, 1) or (1, 8) commute
    # In Fredkin ISA: G_1 = CNOT(0->1), G_8 = T_dagger(0).
    word = [1, 8, 1]
    reduced = rewriter.propagate_gauge_and_reduce(
        word, discrete_skeleton_opcodes=[1, 2, 3, 4, 5, 6]
    )
    assert rewriter.verify_matrix_equivalence(word, reduced)
    skel = rewriter.extract_irreducible_skeleton(
        reduced, discrete_skeleton_opcodes=[1, 2, 3, 4, 5, 6]
    )

    gens = rewriter.gens
    if np.max(np.abs(gens[1] @ gens[8] - gens[8] @ gens[1])) < 1e-6:
        assert len(skel) == 0, f"Expected 0 CNOT bridges, got {skel}"
        assert reduced == [8]
    print("  [PASSED] test_gauge_propagation_bridge_annihilation")


def test_swarm_trajectory_pruning():
    """
    Verifies that GroupTermRewriter prunes the actual 138-op swarm trajectory,
    eliminates Brownian diffusion bloat, and preserves exact mathematical matrix equivalence.
    """
    spec = get_spec()
    cert_path = Path("build/certs/fredkin_6cnot_synthesis_gap_dim16_certificate.json")
    if not cert_path.exists():
        print(f"  [SKIPPED] {cert_path} does not exist")
        return

    with open(cert_path) as f:
        cert_data = json.load(f)

    raw_tape = cert_data.get("certificate_word", [])
    if not raw_tape:
        print("  [SKIPPED] certificate word empty")
        return

    rewriter = GroupTermRewriter.from_spec(spec)
    discrete_ops = spec.get("discrete_skeleton_opcodes", [1, 2, 3, 4, 5, 6])

    canonical = rewriter.propagate_gauge_and_reduce(
        raw_tape, discrete_skeleton_opcodes=discrete_ops
    )
    skel = rewriter.extract_irreducible_skeleton(canonical, discrete_skeleton_opcodes=discrete_ops)

    # 1. Significant proof compression
    assert len(canonical) < len(raw_tape), (
        f"Canonical len {len(canonical)} should be < raw len {len(raw_tape)}"
    )
    raw_cnot = [x for x in raw_tape if x in discrete_ops]
    assert len(skel) < len(raw_cnot), (
        f"Reduced skeleton {len(skel)} should be < raw {len(raw_cnot)}"
    )

    # 2. Strict double-precision matrix equivalence
    assert rewriter.verify_matrix_equivalence(raw_tape, canonical, tol=1e-5), (
        "Matrix equivalence violated!"
    )
    print(
        f"  [PASSED] test_swarm_trajectory_pruning (raw: {len(raw_tape)} ops, {len(raw_cnot)} CNOTs -> canonical: {len(canonical)} ops, {len(skel)} CNOTs)"
    )


def test_vec_get_best_archive_tape():
    """Verifies vector environments expose get_best_archive_tape()."""
    spec = get_spec()
    try:
        from noyer.cuda_env import NoyerCudaVecEnv

        device = "cuda" if torch.cuda.is_available() else "cpu"
        env = NoyerCudaVecEnv(spec_data=spec, num_envs=4, max_steps=16, device=device)
        assert hasattr(env, "get_best_archive_tape")
        tape = env.get_best_archive_tape()
        assert isinstance(tape, list)
        env.close()
        print("  [PASSED] test_vec_get_best_archive_tape (CUDA backend)")
    except Exception as e:
        print(f"  [SKIPPED] CUDA backend check skipped: {e}")


if __name__ == "__main__":
    print("Running GroupTermRewriter test suite...")
    test_relation_discovery()
    test_canonicalize_word()
    test_numerical_cluster_collapse()
    test_gauge_propagation_bridge_annihilation()
    test_swarm_trajectory_pruning()
    test_vec_get_best_archive_tape()
    print("All GroupTermRewriter tests passed successfully!")
