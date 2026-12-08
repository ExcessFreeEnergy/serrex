"""
Abstract Term Rewriting System (TRS) on Finitely Presented Groups <A | R>.

Derived purely from matrix representations without domain-specific quantum heuristics.
Provides:
1. Automated compile-time group relation discovery up to depth 3 (Coxeter/braids, orders, commutators, cycles).
2. Confluent word canonicalization (inverse cancellation, torsion modding, commutation bubbling).
3. Numerical cluster collapse resolving the multi-token continuous identity trap.
4. Continuous gauge propagation through discrete bridges triggering bridge annihilation.
5. Extraction and mathematical verification of irreducible proof skeletons (k_eff).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def discover_group_relations(
    generators: list[np.ndarray] | dict[int, np.ndarray],
    dim: int,
    max_order: int = 16,
    discover_depth3: bool = True,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """
    Discovers presentation relations of the finite generator set via matrix arithmetic.

    Args:
        generators: List or dict of generator matrices (np.ndarray of shape (dim, dim)).
        dim: Matrix dimension.
        max_order: Maximum torsion order to test (default 16).
        discover_depth3: If True, evaluates all |A|^3 triples for braids and cycles.
        tol: Maximum Frobenius/infinity norm difference for identity/equality.

    Returns:
        Dictionary of discovered relations:
            - 'orders': dict[int, int] (op -> order p where G^p = I)
            - 'inverses': dict[int, int] (op -> op_inv where G_inv @ G = I)
            - 'pair_reductions': dict[tuple[int, int], int] ((a, b) -> c where G_b @ G_a = G_c)
            - 'commutators': list[tuple[int, int]] ((a, b) with a > b where [G_a, G_b] = 0)
            - 'braids': list[tuple[int, int]] ((a, b) with a > b where G_a G_b G_a = G_b G_a G_b)
            - 'involution_conjugations': dict[tuple[int, int, int], int] ((a, b, a) -> c)
            - 'order3_cycles': list[tuple[int, int, int]] ((a, b, c) where G_c G_b G_a = I)
            - 'triple_reductions': dict[tuple[int, int, int], int] ((a, b, c) -> d)
            - 'identity_op': int | None
    """
    if isinstance(generators, dict):
        gens_list = [np.array(generators[i], dtype=np.float64) for i in sorted(generators.keys())]
    else:
        gens_list = [np.array(g, dtype=np.float64) for g in generators]

    gens_tensor = np.stack(gens_list)  # (N, dim, dim)
    N, d, _ = gens_tensor.shape
    eye = np.eye(d, dtype=np.float64)

    # Detect identity generator
    identity_op: int | None = None
    for i in range(N):
        if np.max(np.abs(gens_tensor[i] - eye)) < tol:
            identity_op = i
            break

    # Depth 1: Generator Torsion / Orders
    orders: dict[int, int] = {}
    for i in range(N):
        cur = gens_tensor[i].copy()
        for p in range(1, max_order + 1):
            if np.max(np.abs(cur - eye)) < tol:
                orders[i] = p
                break
            cur = cur @ gens_tensor[i]

    # Depth 2: Pair products G_b @ G_a
    # Notice: In word [a, b], 'a' is applied first, then 'b', so the composite matrix is G_b @ G_a.
    # pairs[b, a] = gens_tensor[b] @ gens_tensor[a]
    pairs = np.matmul(gens_tensor[:, None, :, :], gens_tensor[None, :, :, :])  # (N, N, d, d)

    # Inverses: pairs[b, a] == eye
    diff_eye = np.max(np.abs(pairs - eye), axis=(-2, -1))
    inv_b, inv_a = np.where(diff_eye < tol)
    inverses: dict[int, int] = {int(a): int(b) for a, b in zip(inv_a, inv_b, strict=True)}

    # Pair reductions: pairs[b, a] == gens_tensor[c] (chunked over b to keep memory O(N^2 d^2))
    pair_reductions: dict[tuple[int, int], int] = {}
    for b_i in range(N):
        if b_i == identity_op:
            continue
        diff_b = np.max(
            np.abs(pairs[b_i, :, None, :, :] - gens_tensor[None, :, :, :]), axis=(-2, -1)
        )
        pr_a, pr_c = np.where(diff_b < tol)
        for a_val, c_val in zip(pr_a, pr_c, strict=True):
            a_i, c_i = int(a_val), int(c_val)
            if a_i != identity_op:
                pair_reductions[(a_i, b_i)] = c_i

    # Commutators: pairs[b, a] == pairs[a, b] for a > b
    diff_comm = np.max(np.abs(pairs - np.swapaxes(pairs, 0, 1)), axis=(-2, -1))
    c_a, c_b = np.where((diff_comm < tol) & (np.arange(N)[:, None] > np.arange(N)[None, :]))
    commutators = [(int(a), int(b)) for a, b in zip(c_a, c_b, strict=True)]

    braids: list[tuple[int, int]] = []
    inv_conj: dict[tuple[int, int, int], int] = {}
    order3_cycles: list[tuple[int, int, int]] = []
    triple_reductions: dict[tuple[int, int, int], int] = {}

    if discover_depth3:
        # Braid relations: G_a G_b G_a == G_b G_a G_b for a > b without allocating (N^3, d, d)
        for a in range(N):
            if a == identity_op:
                continue
            for b in range(a):
                if b == identity_op:
                    continue
                lhs = gens_tensor[a] @ pairs[b, a]
                rhs = gens_tensor[b] @ pairs[a, b]
                if np.max(np.abs(lhs - rhs)) < tol:
                    braids.append((a, b))

        # Order-3 cycles & triple reductions processed per slice c with Holder-exact dot-product filter
        # so peak temporary memory is O(N^2 d^2) instead of O(N^4 d^2).
        rng_sig = np.random.default_rng(0)
        sig_proj = rng_sig.standard_normal((d * d, 2))
        sig_l1 = np.sum(np.abs(sig_proj), axis=0)  # shape (2,)
        gens_flat = gens_tensor.reshape(N, d * d)
        gens_sig = gens_flat @ sig_proj  # (N, 2)
        eye_sig = eye.reshape(1, d * d) @ sig_proj  # (1, 2)
        sig_thresh = np.maximum(tol * sig_l1, 1e-12)

        for c_i in range(N):
            if c_i == identity_op:
                continue
            triples_c = np.matmul(gens_tensor[c_i], pairs).reshape(N * N, d, d)
            tc_flat = triples_c.reshape(N * N, d * d)
            tc_sig = tc_flat @ sig_proj  # (N^2, 2)

            # Exact order-3 cycles: G_c @ pairs[b, a] == eye
            cand_eye = np.where(np.all(np.abs(tc_sig - eye_sig) < sig_thresh, axis=1))[0]
            for idx in cand_eye:
                b_op = int(idx // N)
                a_op = int(idx % N)
                if a_op != identity_op and b_op != identity_op:
                    if np.max(np.abs(triples_c[idx] - eye)) < tol:
                        order3_cycles.append((a_op, b_op, c_i))

            # Exact triple reductions: G_c @ pairs[b, a] == G_d
            cand_mask = (np.abs(tc_sig[:, None, 0] - gens_sig[None, :, 0]) < sig_thresh[0]) & (
                np.abs(tc_sig[:, None, 1] - gens_sig[None, :, 1]) < sig_thresh[1]
            )
            cand_idx, cand_d = np.where(cand_mask)
            for idx, d_op in zip(cand_idx, cand_d, strict=True):
                b_op = int(idx // N)
                a_op = int(idx % N)
                d_i = int(d_op)
                if a_op != identity_op and b_op != identity_op and d_i != identity_op:
                    if np.max(np.abs(triples_c[idx] - gens_tensor[d_i])) < tol:
                        triple_reductions[(a_op, b_op, c_i)] = d_i

    # Absorbing Zero Element Detection: 0 matrix or Z @ G == Z and G @ Z == Z for all G
    zero_op: int | None = None
    for i in range(N):
        if np.max(np.abs(gens_tensor[i])) < tol:
            zero_op = i
            break
    if zero_op is None:
        for i in range(N):
            is_absorbing = True
            for j in range(N):
                if np.max(np.abs(gens_tensor[i] @ gens_tensor[j] - gens_tensor[i])) >= tol:
                    is_absorbing = False
                    break
                if np.max(np.abs(gens_tensor[j] @ gens_tensor[i] - gens_tensor[i])) >= tol:
                    is_absorbing = False
                    break
            if is_absorbing:
                zero_op = i
                break

    # Idempotent Detection: G @ G == G (non-identity)
    idempotents: set[int] = set()
    for i in range(N):
        if i == identity_op:
            continue
        if np.max(np.abs(gens_tensor[i] @ gens_tensor[i] - gens_tensor[i])) < tol:
            idempotents.add(i)

    # Singular Generators Detection: det(G) == 0
    singular_generators: set[int] = set()
    for i in range(N):
        if abs(float(np.linalg.det(gens_tensor[i]))) < tol:
            singular_generators.add(i)

    return {
        "orders": orders,
        "inverses": inverses,
        "pair_reductions": pair_reductions,
        "commutators": commutators,
        "braids": braids,
        "involution_conjugations": inv_conj,
        "order3_cycles": order3_cycles,
        "triple_reductions": triple_reductions,
        "identity_op": identity_op,
        "zero_op": zero_op,
        "idempotents": sorted(idempotents),
        "singular_generators": sorted(singular_generators),
    }


class GroupTermRewriter:
    """
    Term Rewriting System for word reduction and gauge propagation on finitely presented groups.
    """

    def __init__(
        self,
        generators: list[np.ndarray] | dict[int, np.ndarray],
        dim: int,
        relations: dict[str, Any] | None = None,
        tol: float = 1e-6,
    ):
        self.dim = int(dim)
        self.tol = float(tol)
        if isinstance(generators, dict):
            self.gens = {int(k): np.array(v, dtype=np.float64) for k, v in generators.items()}
        else:
            self.gens = {i: np.array(g, dtype=np.float64) for i, g in enumerate(generators)}

        if relations is not None and "orders" in relations:
            self.relations = relations
        else:
            self.relations = discover_group_relations(self.gens, self.dim, tol=self.tol)

        self.orders: dict[int, int] = self.relations.get("orders", {})
        self.inverses: dict[int, int] = self.relations.get("inverses", {})
        self.pair_reductions: dict[tuple[int, int], int] = self.relations.get("pair_reductions", {})
        comm_pairs = self.relations.get("commutators", [])
        self.commutators: set[tuple[int, int]] = set(tuple(p) for p in comm_pairs)
        self.braids: set[tuple[int, int]] = set(tuple(b) for b in self.relations.get("braids", []))
        self.order3_cycles: set[tuple[int, int, int]] = set(
            tuple(c) for c in self.relations.get("order3_cycles", [])
        )
        self.triple_reductions: dict[tuple[int, int, int], int] = self.relations.get(
            "triple_reductions", {}
        )
        self.identity_op: int | None = self.relations.get("identity_op")
        self.zero_op: int | None = self.relations.get("zero_op")
        self.idempotents: set[int] = set(self.relations.get("idempotents", []))
        self.singular_generators: set[int] = set(self.relations.get("singular_generators", []))
        self.eye = np.eye(self.dim, dtype=np.float64)

    @classmethod
    def from_spec(cls, spec_data: dict[str, Any]) -> GroupTermRewriter:
        dim = int(spec_data.get("active_dim", spec_data.get("dimension", 16)))
        if "generators" in spec_data:
            gens = [np.array(g, dtype=np.float64) for g in spec_data["generators"]]
        elif "generator_vectors" in spec_data:
            gens = []
            for g_vec in spec_data["generator_vectors"]:
                m = np.zeros((dim, dim), dtype=np.float64)
                for x, dst in enumerate(g_vec):
                    m[int(dst), x] = 1.0
                gens.append(m)
        else:
            from serrex.compiler import (
                TRANSFORM_CONJUGACY_PAIR,
                TRANSFORM_LEFT_MULT,
                TRANSFORM_MAP,
                build_solvable_isa,
                build_symplectic_isa,
            )

            ttype = TRANSFORM_MAP.get(
                spec_data.get("transform_type", TRANSFORM_LEFT_MULT), TRANSFORM_LEFT_MULT
            )
            if ttype == TRANSFORM_CONJUGACY_PAIR:
                gens = [g.astype(np.float64) for g in build_solvable_isa(dim)]
            else:
                gens = [g.astype(np.float64) for g in build_symplectic_isa(dim)]

        cached_rel = spec_data.get("group_relations") or spec_data.get("monoid_relations")
        return cls(gens, dim, relations=cached_rel)

    def get_word_matrix(self, word: list[int]) -> np.ndarray:
        """
        Computes the composite operator matrix of the action word sequence.
        For word [w_0, w_1, ..., w_{k-1}], the composite matrix is G_{w_{k-1}} ... G_{w_0}.
        """
        M = self.eye.copy()
        for op in word:
            if op not in self.gens:
                continue
            M = self.gens[op] @ M
        return M

    def verify_matrix_equivalence(
        self, original_word: list[int], reduced_word: list[int], tol: float = 1e-5
    ) -> bool:
        """
        Validates that original_word and reduced_word produce identical composite operators.
        """
        M_orig = self.get_word_matrix(original_word)
        M_red = self.get_word_matrix(reduced_word)
        diff = np.max(np.abs(M_orig - M_red))
        return bool(diff < tol)

    def canonicalize_word(self, word: list[int]) -> list[int]:
        """
        Applies confluent rewrite rules until reaching an algebraic fixed point:
        - Removes identity tokens
        - Collapses absorbing zero elements (w -> [zero_op])
        - Collapses idempotent runs (P^k -> P for k >= 2)
        - Cancels adjacent inverses (g * g_inv -> epsilon)
        - Torsion modding (g^p -> epsilon, g^k -> g^{k mod p})
        - Pair reductions (g_a * g_b -> g_c)
        - Triple reductions & order-3 cycles
        - Braid relations (a b a -> b a b for a > b)
        - Commutation bubbling (lexicographically normalizes commuting pairs)
        """
        cur = [int(x) for x in word]
        changed = True
        max_passes = 100
        passes = 0

        while changed and passes < max_passes:
            changed = False
            passes += 1

            # 1. Strip identity
            if self.identity_op is not None:
                new_w = [x for x in cur if x != self.identity_op]
                if len(new_w) != len(cur):
                    cur = new_w
                    changed = True
                    continue

            # 2. Absorbing zero element collapse
            if self.zero_op is not None and self.zero_op in cur:
                if len(cur) > 1:
                    cur = [self.zero_op]
                    changed = True
                    continue

            # 3. Idempotent collapse: P^k -> P (for k >= 2)
            i = 0
            new_w = []
            while i < len(cur):
                if cur[i] in self.idempotents:
                    new_w.append(cur[i])
                    j = i + 1
                    while j < len(cur) and cur[j] == cur[i]:
                        j += 1
                    if j > i + 1:
                        changed = True
                    i = j
                else:
                    new_w.append(cur[i])
                    i += 1
            if changed:
                cur = new_w
                continue

            # 4. Adjacent inverse cancellation
            i = 0
            new_w = []
            while i < len(cur):
                inv_target = self.inverses.get(cur[i])
                if (
                    i + 1 < len(cur)
                    and inv_target is not None
                    and inv_target not in (255, -1)
                    and inv_target == cur[i + 1]
                ):
                    i += 2
                    changed = True
                else:
                    new_w.append(cur[i])
                    i += 1
            if changed:
                cur = new_w
                continue

            # 5. Torsion / Order modding on consecutive identical opcodes
            i = 0
            new_w = []
            while i < len(cur):
                j = i
                while j < len(cur) and cur[j] == cur[i]:
                    j += 1
                run_len = j - i
                p = self.orders.get(cur[i], 0)
                if p > 0 and run_len >= p:
                    rem = run_len % p
                    new_w.extend([cur[i]] * rem)
                    changed = True
                    i = j
                else:
                    new_w.extend(cur[i:j])
                    i = j
            if changed:
                cur = new_w
                continue

            # 4. Pair reductions
            i = 0
            new_w = []
            while i < len(cur):
                if i + 1 < len(cur) and (cur[i], cur[i + 1]) in self.pair_reductions:
                    new_w.append(self.pair_reductions[(cur[i], cur[i + 1])])
                    i += 2
                    changed = True
                else:
                    new_w.append(cur[i])
                    i += 1
            if changed:
                cur = new_w
                continue

            # 5. Triple reductions & order-3 cycles
            i = 0
            new_w = []
            while i < len(cur):
                if i + 2 < len(cur) and (cur[i], cur[i + 1], cur[i + 2]) in self.triple_reductions:
                    new_w.append(self.triple_reductions[(cur[i], cur[i + 1], cur[i + 2])])
                    i += 3
                    changed = True
                elif i + 2 < len(cur) and (cur[i], cur[i + 1], cur[i + 2]) in self.order3_cycles:
                    i += 3
                    changed = True
                else:
                    new_w.append(cur[i])
                    i += 1
            if changed:
                cur = new_w
                continue

            # 6. Braid relations: a b a -> b a b (orienting higher index to lower)
            i = 0
            new_w = []
            while i < len(cur):
                if i + 2 < len(cur) and cur[i] == cur[i + 2]:
                    a, b = cur[i], cur[i + 1]
                    if (a, b) in self.braids and a > b:
                        new_w.extend([b, a, b])
                        i += 3
                        changed = True
                        continue
                new_w.append(cur[i])
                i += 1
            if changed:
                cur = new_w
                continue

            # 7. Commutation bubbling: sort commuting adjacent pairs
            for idx in range(len(cur) - 1):
                a, b = cur[idx], cur[idx + 1]
                if a > b and ((a, b) in self.commutators or (b, a) in self.commutators):
                    cur[idx], cur[idx + 1] = b, a
                    changed = True

        return cur

    def propagate_gauge_and_reduce(
        self,
        word: list[int],
        discrete_skeleton_opcodes: list[int] | set[int] | None = None,
    ) -> list[int]:
        """
        Performs continuous gauge propagation and bridge collision reduction:
        1. Canonicalizes the word.
        2. Partitions into alternating continuous clusters H_i and discrete bridges d_i.
        3. Collapses identity-equivalent continuous clusters (||H_i - I|| < tol -> epsilon).
        4. Slides commuting continuous clusters past bridges.
        5. Collides adjacent identical involution bridges (d * d -> epsilon).
        6. Repeats until fixed point.
        """
        if discrete_skeleton_opcodes is None:
            # Default to all order-2 involutions (discrete bridges / CNOTs)
            discrete_set = {
                op for op, p in self.orders.items() if p == 2 and op != self.identity_op
            }
        else:
            discrete_set = set(discrete_skeleton_opcodes)

        cur = self.canonicalize_word(word)
        outer_changed = True
        outer_passes = 0
        max_outer = 50

        while outer_changed and outer_passes < max_outer:
            outer_changed = False
            outer_passes += 1

            # Partition into clusters and bridges: H_0, d_1, H_1, d_2, ..., H_k
            clusters: list[list[int]] = []
            bridges: list[int] = []
            cur_cluster: list[int] = []

            for op in cur:
                if op in discrete_set:
                    clusters.append(cur_cluster)
                    bridges.append(op)
                    cur_cluster = []
                else:
                    cur_cluster.append(op)
            clusters.append(cur_cluster)

            # Step 1: Numerical Cluster Collapse
            for idx in range(len(clusters)):
                if len(clusters[idx]) > 0:
                    mat_c = self.get_word_matrix(clusters[idx])
                    if np.max(np.abs(mat_c - self.eye)) < self.tol:
                        clusters[idx] = []
                        outer_changed = True

            # Step 2: Commutation Sliding & Gauge Propagation
            # Check if any cluster commutes with adjacent bridge
            new_word: list[int] = []
            i = 0
            while i < len(bridges):
                c_left = clusters[i]
                b = bridges[i]

                # Check if c_left commutes with bridge b: M_c @ G_b == G_b @ M_c
                if len(c_left) > 0:
                    mat_c = self.get_word_matrix(c_left)
                    g_b = self.gens[b]
                    if np.max(np.abs(mat_c @ g_b - g_b @ mat_c)) < self.tol:
                        # Slide c_left to the right past bridge b
                        new_word.append(b)
                        clusters[i + 1] = list(c_left) + list(clusters[i + 1])
                        clusters[i] = []
                        outer_changed = True
                        i += 1
                        continue

                new_word.extend(c_left)
                new_word.append(b)
                i += 1

            new_word.extend(clusters[-1])

            can_w = self.canonicalize_word(new_word)
            if can_w != cur:
                cur = can_w
                outer_changed = True

        return cur

    def extract_irreducible_skeleton(
        self,
        word: list[int],
        discrete_skeleton_opcodes: list[int] | set[int] | None = None,
    ) -> list[int]:
        """
        Extracts the sequence of discrete skeleton bridge opcodes from a word.
        """
        if discrete_skeleton_opcodes is None:
            discrete_set = {
                op for op, p in self.orders.items() if p == 2 and op != self.identity_op
            }
        else:
            discrete_set = set(discrete_skeleton_opcodes)
        return [op for op in word if op in discrete_set]


discover_monoid_relations = discover_group_relations


class MonoidTermRewriter(GroupTermRewriter):
    """
    Term Rewriting System for monoids and semigroups (supporting idempotents and non-invertible elements).
    """

    pass
