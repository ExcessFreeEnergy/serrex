"""
Native CUDA Cayley-Graph Test-Time Search Swarm:
Ultra-high-throughput test-time search over Cayley graphs Gamma(G, S) and digraphs Gamma(M, S).
Uses batched Tensor Core GEMM expansions, discretized random projection hashing,
Go-Explore stepping-stone archives, and host-offloaded backtracking.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rich.console import Console

from serrex.compiler import (
    ALGEBRA_GROUP,
    ALGEBRA_MONOID,
    LOSS_INVARIANT_SUBSPACE,
    LOSS_LIE_SOLVABILITY,
    LOSS_SPECTRAL_DIAGONAL,
    LOSS_SUBSPACE_CONTAINMENT,
    LOSS_SYMPLECTIC_IDENTITY,
    LOSS_TARGET_MATRIX,
    NO_INVERSE,
    TRANSFORM_CONJUGACY_PAIR,
    TRANSFORM_LEFT_MULT,
    build_solvable_isa,
    build_symplectic_isa,
)


class CayleySearchSwarm:
    """
    High-performance GPU Cayley Graph Search Engine.
    Navigates Lie group and semigroup representations with tens of millions of expansions/sec.
    """

    def __init__(
        self,
        spec_data: dict[str, Any],
        beam_width: int = 16384,
        max_depth: int = 64,
        device: str | torch.device | None = None,
        hash_delta: float = 1e-3,
        solve_threshold: float = 1e-6,
        archive_ratio: float = 0.20,
        stagnation_limit: int = 3,
        cost_weight: float = 0.001,
        max_dilation: float = 10.0,
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device

        self.spec_data = spec_data
        self.dim = int(spec_data.get("active_dim", spec_data.get("dim", 8)))
        raw_beam = int(beam_width)
        if self.dim > 16:
            # Bound VRAM footprint for large dimensions (e.g. d=48, d=64) in PyTorch fallback
            max_vram_beam = max(1024, int(65536 * (16.0 / self.dim) ** 2))
            self.beam_width = min(raw_beam, max_vram_beam)
        else:
            self.beam_width = raw_beam
        self.max_depth = int(max_depth)
        self.hash_delta = float(hash_delta)
        self.solve_threshold = float(solve_threshold)
        self.archive_ratio = float(archive_ratio)
        self.stagnation_limit = int(stagnation_limit)
        self.cost_weight = float(cost_weight)
        self.max_dilation = float(max_dilation)

        # Parse problem specification
        self.dim = int(spec_data.get("active_dim", spec_data.get("dim", 8)))
        self.transform_type = (
            TRANSFORM_LEFT_MULT
            if spec_data.get("transform_type") in [1, "TRANSFORM_LEFT_MULT"]
            else TRANSFORM_CONJUGACY_PAIR
        )

        loss_mode_raw = spec_data.get("loss_mode", 0)
        loss_map = {
            "LOSS_LIE_SOLVABILITY": LOSS_LIE_SOLVABILITY,
            "LOSS_SYMPLECTIC_IDENTITY": LOSS_SYMPLECTIC_IDENTITY,
            "LOSS_INVARIANT_SUBSPACE": LOSS_INVARIANT_SUBSPACE,
            "LOSS_SPECTRAL_DIAGONAL": LOSS_SPECTRAL_DIAGONAL,
            "LOSS_TARGET_MATRIX": LOSS_TARGET_MATRIX,
            "LOSS_SUBSPACE_CONTAINMENT": LOSS_SUBSPACE_CONTAINMENT,
        }
        self.loss_mode = loss_map.get(loss_mode_raw, loss_mode_raw)

        algebra_raw = spec_data.get("algebra_type", 0)
        self.algebra_type = (
            ALGEBRA_MONOID
            if algebra_raw in [1, "ALGEBRA_MONOID", "monoid", "semigroup"]
            else ALGEBRA_GROUP
        )
        self.target_rank = int(spec_data.get("target_rank", self.dim))

        # Ground state initial matrices
        init_a = np.array(spec_data.get("canonical_a", np.eye(self.dim)), dtype=np.float32)
        if init_a.ndim == 1:
            init_a = init_a.reshape(self.dim, self.dim)
        self.init_a = torch.tensor(init_a, device=self.device, dtype=torch.float32)

        init_b = np.array(
            spec_data.get("canonical_b", np.zeros((self.dim, self.dim))), dtype=np.float32
        )
        if init_b.ndim == 1:
            init_b = init_b.reshape(self.dim, self.dim)
        self.init_b = torch.tensor(init_b, device=self.device, dtype=torch.float32)

        target_m = np.array(spec_data.get("target_mask", np.eye(self.dim)), dtype=np.float32)
        if target_m.ndim == 1:
            target_m = target_m.reshape(self.dim, self.dim)
        self.target_mask = torch.tensor(target_m, device=self.device, dtype=torch.float32)

        self.eye_dim = torch.eye(self.dim, device=self.device, dtype=torch.float32)
        self.base_norm = float((torch.sum(self.init_a**2) + torch.sum(self.init_b**2)).item())
        if self.base_norm < 1e-4:
            self.base_norm = float(self.dim)

        # Load generators and inverse pairing
        raw_gens = spec_data.get("generators", [])
        if not raw_gens:
            if self.transform_type == TRANSFORM_CONJUGACY_PAIR:
                raw_gens = build_solvable_isa(self.dim)
            else:
                raw_gens = build_symplectic_isa(self.dim)

        gens_list: list[torch.Tensor] = []
        for g in raw_gens:
            ga = np.array(g, dtype=np.float32)
            if ga.ndim == 1:
                ga = ga.reshape(self.dim, self.dim)
            gens_list.append(torch.tensor(ga, device=self.device, dtype=torch.float32))

        self.num_generators = len(gens_list)
        self.generators = torch.stack(gens_list, dim=0)  # (K, d, d)

        # Inverses
        raw_inv = spec_data.get("inverse_table", [0] * self.num_generators)
        self.inv_table = torch.tensor(raw_inv, device=self.device, dtype=torch.long)
        invs_list: list[torch.Tensor] = []
        for i, g in enumerate(self.generators):
            inv_idx = int(self.inv_table[i].item()) if i < len(self.inv_table) else 0
            if inv_idx != NO_INVERSE and 0 <= inv_idx < len(self.generators):
                invs_list.append(self.generators[inv_idx])
            else:
                try:
                    invs_list.append(torch.linalg.pinv(g))
                except Exception:
                    invs_list.append(self.eye_dim.clone())
        self.gen_invs = torch.stack(invs_list, dim=0)

        # Singular mask and idempotent mask
        self.singular_mask = torch.zeros(self.num_generators, device=self.device, dtype=torch.bool)
        self.idempotent_mask = torch.zeros(
            self.num_generators, device=self.device, dtype=torch.bool
        )
        for i, g in enumerate(self.generators):
            try:
                det = float(torch.linalg.det(g).abs().item())
                if det < 1e-4:
                    self.singular_mask[i] = True
            except Exception:
                pass
            diff = torch.matmul(g, g) - g
            if float(torch.norm(diff).item()) < 1e-4:
                self.idempotent_mask[i] = True

        # Tril mask for Lie solvability
        self.tril_mask = torch.tril(
            torch.ones((self.dim, self.dim), device=self.device, dtype=torch.bool), diagonal=-1
        )

        # Discretized Random Projection Hash setup
        # Fixed deterministic Gaussian projection matrix R: (m, d*d)
        self.hash_m = 16
        g_rng = torch.Generator(device="cpu").manual_seed(42)
        r_cpu = torch.randn(
            (self.hash_m, self.dim * self.dim), generator=g_rng, dtype=torch.float32
        )
        # Normalize rows
        r_cpu = r_cpu / torch.norm(r_cpu, dim=-1, keepdim=True).clamp_min(1e-6)
        self.proj_matrix = r_cpu.to(self.device)  # (m, d*d)

        # 64-bit integer prime weights for mixing
        self.hash_primes = torch.tensor(
            [
                1000000007,
                1000000009,
                1000000021,
                1000000033,
                1000000087,
                1000000093,
                1000000097,
                1000000103,
                1000000123,
                1000000181,
                1000000207,
                1000000223,
                1000000241,
                1000000271,
                1000000289,
                1000000297,
            ],
            device=self.device,
            dtype=torch.int64,
        )

        # Host-offloaded backtracking structures (strictly < 5.2 MB RAM across 64 depths)
        self.host_parents: list[torch.Tensor] = []  # List of Int32 tensors (B,) on CPU
        self.host_actions: list[torch.Tensor] = []  # List of UInt8 tensors (B,) on CPU

        # Transposition table (set of 64-bit hashes seen so far)
        self.visited_hashes: set[int] = set()

        # Go-Explore Stepping-Stone Archive
        # Key: (log_tier, round_trace, rank) -> (state_a, state_b, depth, host_parent_idx, defect)
        self.archive: dict[tuple[int, int, int], dict[str, Any]] = {}
        self.stagnation_counter = 0
        self.best_defect = float("inf")
        self.best_state_info: dict[str, Any] | None = None

        # Active frontier (starts with 1 node: ground state S0)
        self.frontier_a = self.init_a.unsqueeze(0).clone()  # (B_curr, d, d)
        self.frontier_b = self.init_b.unsqueeze(0).clone()  # (B_curr, d, d)
        self.frontier_depth = torch.zeros(1, device=self.device, dtype=torch.int32)
        self.frontier_last_action = torch.zeros(1, device=self.device, dtype=torch.long)
        self.frontier_defects = self._compute_losses(self.frontier_a, self.frontier_b)

        # Register initial state
        init_h = self.compute_projected_hashes(self.frontier_a, self.frontier_b)[0].item()
        self.visited_hashes.add(int(init_h))
        self._update_archive(
            self.frontier_a, self.frontier_b, self.frontier_defects, depth=0, parent_indices=None
        )

    def compute_projected_hashes(self, mat_a: torch.Tensor, mat_b: torch.Tensor) -> torch.Tensor:
        """
        Discretized Random Projection Hash:
        z(S) = round((R @ vec(S)) / delta)
        Maps algebraic representation to robust 64-bit integer hashes.
        Commuting paths [G_a, G_b] = 0 map to the identical hash key.
        """
        b = mat_a.shape[0]
        flat_a = mat_a.reshape(b, -1)
        flat = flat_a
        if self.transform_type == TRANSFORM_CONJUGACY_PAIR:
            flat_b = mat_b.reshape(b, -1)
            flat = flat_a + 0.314159 * flat_b

        # Project: (B, m)
        proj = torch.matmul(flat, self.proj_matrix.T)
        # Discretize: (B, m) in int64
        z = torch.round(proj / self.hash_delta).to(torch.int64)
        # Hash mixing: (B,)
        h = torch.sum(z * self.hash_primes.unsqueeze(0), dim=-1)
        return h

    def _compute_losses(self, mat_a: torch.Tensor, mat_b: torch.Tensor) -> torch.Tensor:
        """Vectorized computation of algebraic defect on GPU."""
        a = mat_a
        b = mat_b
        dim_f = float(self.dim)

        if self.loss_mode == LOSS_LIE_SOLVABILITY:
            loss_a = (a[:, self.tril_mask] ** 2).sum(dim=-1)
            loss_b = (b[:, self.tril_mask] ** 2).sum(dim=-1)
            return torch.clamp_min((loss_a + loss_b) / (1.0 + self.base_norm), 0.0)

        elif self.loss_mode == LOSS_SYMPLECTIC_IDENTITY:
            # Trace identity: ||A - I||_F^2 / d = (||A||_F^2 + d - 2*Tr(A)) / d
            tr = torch.diagonal(a, dim1=-2, dim2=-1).sum(dim=-1)
            norm_sq = (a**2).sum(dim=(-2, -1))
            return torch.clamp_min((norm_sq + dim_f - 2.0 * tr) / dim_f, 0.0)

        elif self.loss_mode == LOSS_SPECTRAL_DIAGONAL:
            tot_a = (a**2).sum(dim=(-2, -1))
            diag_a = (torch.diagonal(a, dim1=-2, dim2=-1) ** 2).sum(dim=-1)
            tot_b = (b**2).sum(dim=(-2, -1))
            diag_b = (torch.diagonal(b, dim1=-2, dim2=-1) ** 2).sum(dim=-1)
            return torch.clamp_min((tot_a - diag_a + tot_b - diag_b) / (1.0 + self.base_norm), 0.0)

        elif self.loss_mode == LOSS_TARGET_MATRIX:
            diff = a - self.target_mask.unsqueeze(0)
            norm = self.base_norm if self.base_norm > 1e-4 else dim_f
            return torch.clamp_min((diff**2).sum(dim=(-2, -1)) / norm, 0.0)

        elif self.loss_mode == LOSS_SUBSPACE_CONTAINMENT:
            pi_a = torch.matmul(self.target_mask.unsqueeze(0), a)
            diff = a - pi_a
            norm = self.base_norm if self.base_norm > 1e-4 else dim_f
            return torch.clamp_min((diff**2).sum(dim=(-2, -1)) / norm, 0.0)

        else:  # LOSS_INVARIANT_SUBSPACE
            diff = a - self.target_mask.unsqueeze(0)
            return torch.clamp_min((diff**2).sum(dim=(-2, -1)) / dim_f, 0.0)

    def _update_archive(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        defects: torch.Tensor,
        depth: int,
        parent_indices: torch.Tensor | None,
    ):
        """Discretely bins candidate states into Go-Explore stepping-stone cells."""
        tr = torch.diagonal(mat_a, dim1=-2, dim2=-1).sum(dim=-1).round().to(torch.int32)
        log_tiers = torch.floor(torch.log10(torch.clamp_min(defects, 1e-12))).to(torch.int32)
        n = mat_a.shape[0]

        # Only inspect top candidates to avoid CPU transfer bottleneck
        eval_count = min(n, 256)
        if eval_count <= 0:
            return

        cpu_defects = defects[:eval_count].cpu().tolist()
        cpu_tr = tr[:eval_count].cpu().tolist()
        cpu_tiers = log_tiers[:eval_count].cpu().tolist()

        for idx in range(eval_count):
            d_val = float(cpu_defects[idx])
            cell = (int(cpu_tiers[idx]), int(cpu_tr[idx]), self.dim)
            if cell not in self.archive or d_val < self.archive[cell]["defect"]:
                p_idx = int(parent_indices[idx].item()) if parent_indices is not None else 0
                self.archive[cell] = {
                    "mat_a": mat_a[idx].clone(),
                    "mat_b": mat_b[idx].clone(),
                    "depth": depth,
                    "parent_idx": p_idx,
                    "defect": d_val,
                }

    def expand_batched(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Executes a single Batched GEMM expansion across all frontier nodes and generators.
        Generates B * K candidate children on GPU Tensor Cores.
        Returns:
            cand_a: (B * K, d, d)
            cand_b: (B * K, d, d)
            cand_parents: (B * K,)
            cand_actions: (B * K,)
            cand_depths: (B * K,)
        """
        b_curr = self.frontier_a.shape[0]
        k = self.num_generators

        # Tensor Core Batched Expansion:
        # Frontier: (B, d, d) -> (B, 1, d, d)
        # Generators: (K, d, d) -> (1, K, d, d)
        if self.transform_type == TRANSFORM_LEFT_MULT:
            # S' = G_k @ S
            cand_a = torch.matmul(self.generators.unsqueeze(0), self.frontier_a.unsqueeze(1))
            cand_a = cand_a.reshape(b_curr * k, self.dim, self.dim)
            cand_b = cand_a
        else:
            # S' = G_k @ S @ G_inv_k
            g_4d = self.generators.unsqueeze(0)
            g_inv_4d = self.gen_invs.unsqueeze(0)
            cand_a = torch.matmul(torch.matmul(g_4d, self.frontier_a.unsqueeze(1)), g_inv_4d)
            cand_a = cand_a.reshape(b_curr * k, self.dim, self.dim)
            cand_b = torch.matmul(torch.matmul(g_4d, self.frontier_b.unsqueeze(1)), g_inv_4d)
            cand_b = cand_b.reshape(b_curr * k, self.dim, self.dim)

        cand_parents = (
            torch.arange(b_curr, device=self.device, dtype=torch.int32)
            .unsqueeze(1)
            .expand(b_curr, k)
            .reshape(-1)
        )
        cand_actions = (
            torch.arange(k, device=self.device, dtype=torch.long)
            .unsqueeze(0)
            .expand(b_curr, k)
            .reshape(-1)
        )
        parent_depths = self.frontier_depth[cand_parents]
        cand_depths = parent_depths + 1

        return cand_a, cand_b, cand_parents, cand_actions, cand_depths

    def prune_candidates(
        self,
        cand_a: torch.Tensor,
        cand_b: torch.Tensor,
        cand_parents: torch.Tensor,
        cand_actions: torch.Tensor,
        cand_depths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        GPU Candidate Pruning:
        1. Discard OP_NOOP (action 0).
        2. Discard immediate inverse cycles: action == inv_table[parent_action].
        3. Discard idempotent duplicates: action == parent_action if generator is idempotent.
        4. Option A Absorbing Trap: Prune if singular generator reduces rank below target_rank.
        5. Boundary Guard: Prune if Frobenius norm exceeds dilation limit.
        6. Transposition Table: Prune already-visited 64-bit projected hashes.
        """
        parent_actions = self.frontier_last_action[cand_parents]

        # 1. Reject NOOP
        valid = cand_actions > 0

        # 2. Reject inverse cycles
        parent_invs = self.inv_table[parent_actions]
        is_inv_cycle = (cand_actions == parent_invs) & (parent_invs != NO_INVERSE)
        valid = valid & (~is_inv_cycle)

        # 3. Reject idempotent repeat
        is_idem = self.idempotent_mask[cand_actions] & (cand_actions == parent_actions)
        valid = valid & (~is_idem)

        # 4. Boundary guard (dilation limit)
        f_norm = torch.sum(cand_a**2, dim=(-2, -1))
        ref_norm = self.base_norm if self.base_norm > 1e-4 else float(self.dim)
        is_exploded = f_norm > (self.max_dilation**2 * ref_norm)
        valid = valid & (~is_exploded) & torch.isfinite(f_norm)

        # 5. Monoid selective rank check
        if self.algebra_type == ALGEBRA_MONOID and self.target_rank > 0:
            is_sing = self.singular_mask[cand_actions] & valid
            if is_sing.any():
                sing_idx = torch.where(is_sing)[0]
                ranks = torch.linalg.matrix_rank(cand_a[sing_idx])
                collapsed = ranks < self.target_rank
                valid[sing_idx[collapsed]] = False

        if not valid.any():
            # Keep at least best non-exploding candidate to avoid empty frontier
            fallback_idx = torch.argmin(f_norm)
            valid[fallback_idx] = True

        surviving_idx = torch.where(valid)[0]
        c_a = cand_a[surviving_idx]
        c_b = cand_b[surviving_idx]
        c_par = cand_parents[surviving_idx]
        c_act = cand_actions[surviving_idx]
        c_dep = cand_depths[surviving_idx]

        # 6. Transposition Deduplication via Discretized Random Projection Hash
        hashes = self.compute_projected_hashes(c_a, c_b)
        cpu_hashes = hashes.cpu().tolist()

        keep_list = [True] * len(cpu_hashes)
        batch_seen: set[int] = set()

        for i, h_val in enumerate(cpu_hashes):
            h_int = int(h_val)
            if h_int in self.visited_hashes or h_int in batch_seen:
                keep_list[i] = False
            else:
                batch_seen.add(h_int)

        keep_mask = torch.tensor(keep_list, device=self.device, dtype=torch.bool)

        if keep_mask.any():
            final_idx = torch.where(keep_mask)[0]
            for h_int in batch_seen:
                self.visited_hashes.add(h_int)
            return (
                c_a[final_idx],
                c_b[final_idx],
                c_par[final_idx],
                c_act[final_idx],
                c_dep[final_idx],
            )
        else:
            # If all are transpositions, retain surviving candidates without adding hashes
            return c_a, c_b, c_par, c_act, c_dep

    def backtrack_word(self, final_parent_idx: int, final_depth: int) -> list[int]:
        """
        Reconstructs the winning integer generator word from host CPU parent arrays in O(k) time.
        Consumes strictly microsecond latency and zero VRAM.
        """
        word: list[int] = []
        curr_idx = int(final_parent_idx)

        for d in range(final_depth - 1, -1, -1):
            if d >= len(self.host_actions):
                continue
            act = int(self.host_actions[d][curr_idx].item())
            word.append(act)
            curr_idx = int(self.host_parents[d][curr_idx].item())

        word.reverse()
        return word

    def step(self) -> tuple[bool, list[int] | None, float]:
        """
        Executes one search expansion cycle:
        1. Batched GEMM expansion (B * K states).
        2. Pruning & Discretized Projected Hashing deduplication.
        3. Priority Scoring & Defect calculation.
        4. Host offloading of (parent_indices, actions_taken).
        5. Top-B selection & Go-Explore archive reseeding on stagnation.
        """
        # 1. Batched GEMM
        c_a, c_b, c_par, c_act, c_dep = self.expand_batched()

        # 2. Pruning & deduplication
        c_a, c_b, c_par, c_act, c_dep = self.prune_candidates(c_a, c_b, c_par, c_act, c_dep)

        # 3. Vectorized defect evaluation
        defects = self._compute_losses(c_a, c_b)
        min_defect_val = float(torch.min(defects).item())
        min_defect_idx = int(torch.argmin(defects).item())

        # Update Go-Explore archive
        curr_depth = int(c_dep[0].item())
        self._update_archive(c_a, c_b, defects, depth=curr_depth, parent_indices=c_par)

        # 4. Check goal condition (L <= solve_threshold)
        if min_defect_val <= self.solve_threshold:
            # Record current level to host before backtracking
            self.host_parents.append(c_par.cpu())
            self.host_actions.append(c_act.to(torch.uint8).cpu())
            winning_word = self.backtrack_word(min_defect_idx, curr_depth)
            return True, winning_word, min_defect_val

        # 5. Top-B Selection (A* / Best-first heuristic score: f(n) = cost_weight * g(n) + h(n))
        f_scores = self.cost_weight * c_dep.float() + defects
        b_next = min(self.beam_width, c_a.shape[0])
        best_indices = torch.topk(f_scores, k=b_next, largest=False).indices

        # 6. Offload parent and action pointers to Host CPU RAM (minimal VRAM footprint)
        self.host_parents.append(c_par[best_indices].cpu())
        self.host_actions.append(c_act[best_indices].to(torch.uint8).cpu())

        # Form next active frontier
        next_a = c_a[best_indices]
        next_b = c_b[best_indices]
        next_dep = c_dep[best_indices]
        next_act = c_act[best_indices]
        next_def = defects[best_indices]

        # 7. Check Stagnation & Go-Explore Archive Reseeding
        if min_defect_val < self.best_defect - 1e-4:
            self.best_defect = min_defect_val
            self.stagnation_counter = 0
        else:
            self.stagnation_counter += 1

        if self.stagnation_counter >= self.stagnation_limit and len(self.archive) > 1:
            reseed_count = int(b_next * self.archive_ratio)
            if reseed_count > 0:
                # Sample diverse stepping stones from archive
                cells = list(self.archive.keys())
                cells.sort(key=lambda c: self.archive[c]["defect"])
                selected_cells = cells[:reseed_count]
                reseed_a = torch.stack([self.archive[c]["mat_a"] for c in selected_cells], dim=0)
                reseed_b = torch.stack([self.archive[c]["mat_b"] for c in selected_cells], dim=0)
                reseed_dep = torch.tensor(
                    [self.archive[c]["depth"] for c in selected_cells],
                    device=self.device,
                    dtype=torch.int32,
                )
                reseed_def = torch.tensor(
                    [self.archive[c]["defect"] for c in selected_cells],
                    device=self.device,
                    dtype=torch.float32,
                )

                # Inject into the tail of the frontier
                inject_len = min(len(selected_cells), b_next)
                if inject_len > 0:
                    next_a[-inject_len:] = reseed_a[:inject_len]
                    next_b[-inject_len:] = reseed_b[:inject_len]
                    next_dep[-inject_len:] = reseed_dep[:inject_len]
                    next_def[-inject_len:] = reseed_def[:inject_len]
                self.stagnation_counter = 0

        self.frontier_a = next_a
        self.frontier_b = next_b
        self.frontier_depth = next_dep
        self.frontier_last_action = next_act
        self.frontier_defects = next_def

        return False, None, min_defect_val

    def _search_native_cuda(
        self,
        timeout: float = 30.0,
        console: Console | None = None,
    ) -> tuple[bool, list[int], float, dict[str, Any]]:
        import ctypes

        class CudaProblemConfig(ctypes.Structure):
            _fields_ = [
                ("dim", ctypes.c_int),
                ("num_generators", ctypes.c_int),
                ("transform_type", ctypes.c_int),
                ("loss_mode", ctypes.c_int),
                ("algebra_type", ctypes.c_int),
                ("target_rank", ctypes.c_int),
                ("base_norm", ctypes.c_float),
                ("init_a", ctypes.POINTER(ctypes.c_float)),
                ("init_b", ctypes.POINTER(ctypes.c_float)),
                ("target_mask", ctypes.POINTER(ctypes.c_float)),
                ("generators", ctypes.POINTER(ctypes.c_float)),
                ("gen_invs", ctypes.POINTER(ctypes.c_float)),
                ("inverse_table", ctypes.POINTER(ctypes.c_int)),
                ("idempotent_mask", ctypes.POINTER(ctypes.c_uint8)),
            ]

        class CudaSwarmStats(ctypes.Structure):
            _fields_ = [
                ("depth_reached", ctypes.c_int),
                ("total_nodes_expanded", ctypes.c_longlong),
                ("duration_sec", ctypes.c_double),
                ("throughput_m_sps", ctypes.c_double),
                ("min_defect", ctypes.c_float),
                ("solved", ctypes.c_int),
                ("winning_word_len", ctypes.c_int),
                ("plateau_detected_steps", ctypes.c_int),
                ("plateau_min_variance", ctypes.c_float),
                ("adaptive_reseed_count", ctypes.c_int),
                ("horizon_extended", ctypes.c_int),
            ]

        lib_path = Path("build/lib/libserrex_cuda_swarm.so").resolve()
        lib = ctypes.CDLL(str(lib_path))

        lib.serrex_cuda_swarm_create.argtypes = [
            ctypes.POINTER(CudaProblemConfig),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
        ]
        lib.serrex_cuda_swarm_create.restype = ctypes.c_void_p

        lib.serrex_cuda_swarm_search.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(CudaSwarmStats),
        ]
        lib.serrex_cuda_swarm_search.restype = ctypes.c_int
        lib.serrex_cuda_swarm_destroy.argtypes = [ctypes.c_void_p]
        lib.serrex_cuda_swarm_destroy.restype = None

        # Prepare contiguous numpy arrays and keep references alive
        init_a_np = np.ascontiguousarray(self.init_a.cpu().numpy(), dtype=np.float32).flatten()
        init_b_np = np.ascontiguousarray(self.init_b.cpu().numpy(), dtype=np.float32).flatten()
        target_mask_np = np.ascontiguousarray(
            self.target_mask.cpu().numpy(), dtype=np.float32
        ).flatten()
        gens_np = np.ascontiguousarray(self.generators.cpu().numpy(), dtype=np.float32).flatten()
        inv_table_np = np.ascontiguousarray(self.inv_table.cpu().numpy(), dtype=np.int32)
        idempotent_np = np.ascontiguousarray(
            self.idempotent_mask.cpu().numpy().astype(np.uint8), dtype=np.uint8
        )

        cfg = CudaProblemConfig()
        cfg.dim = self.dim
        cfg.num_generators = self.num_generators
        cfg.transform_type = self.transform_type
        cfg.loss_mode = self.loss_mode
        cfg.algebra_type = self.algebra_type
        cfg.target_rank = self.target_rank
        cfg.base_norm = self.base_norm
        cfg.init_a = init_a_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        cfg.init_b = init_b_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        cfg.target_mask = target_mask_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        cfg.generators = gens_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        cfg.gen_invs = None
        cfg.inverse_table = inv_table_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        cfg.idempotent_mask = idempotent_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        if console is not None:
            name = self.spec_data.get("name", "serrex_problem")
            console.print(
                f"[bold cyan][cayley-cuda][/bold cyan] Launching 100% Native CUDA Swarm on [bold green]{name}[/bold green] "
                f"(dim={self.dim}, beam={self.beam_width:,}, K={self.num_generators}, engine=[bold magenta]Tensor Core Zero-Copy[/bold magenta])"
            )

        ctx = lib.serrex_cuda_swarm_create(
            ctypes.byref(cfg),
            self.beam_width,
            self.max_depth,
            self.hash_delta,
            self.solve_threshold,
        )
        if not ctx:
            raise RuntimeError("Failed to create serrex_cuda_swarm context")

        try:
            alloc_word_capacity = int(self.max_depth * 1.5 + 16)
            out_word = (ctypes.c_int * alloc_word_capacity)()
            stats = CudaSwarmStats()

            res = lib.serrex_cuda_swarm_search(
                ctx, self.max_depth, float(timeout), out_word, ctypes.byref(stats)
            )

            solved = bool(res)
            attractor_word = list(out_word[: stats.winning_word_len])
            winning_word = attractor_word if solved else []
            final_defect = stats.min_defect

            if console is not None:
                status_color = "bold green" if solved else "bold yellow"
                console.print(
                    f"  [cyan]CUDA Swarm Completed[/cyan] | "
                    f"Solved: [{status_color}]{solved}[/{status_color}] | "
                    f"Depth: {stats.depth_reached:02d} | "
                    f"Defect: [{status_color}]{final_defect:.6f}[/] | "
                    f"Throughput: [bold green]{stats.throughput_m_sps:.1f}M SPS[/bold green] | "
                    f"Total: {stats.total_nodes_expanded:,} nodes ({stats.duration_sec * 1000:.2f}ms)"
                )
                if stats.plateau_detected_steps > 0:
                    ext_str = " (Extended 1.5x)" if stats.horizon_extended else ""
                    console.print(
                        f"  [yellow]Dynamic Plateau Controller[/yellow] | "
                        f"Plateau Steps: [bold magenta]{stats.plateau_detected_steps}[/bold magenta] | "
                        f"Min Variance: {stats.plateau_min_variance:.2e} | "
                        f"Go-Explore Reseed: [bold cyan]{stats.adaptive_reseed_count:,}[/bold cyan] states{ext_str}"
                    )

            meta_report = {
                "solved": solved,
                "depth": stats.depth_reached,
                "total_nodes_expanded": stats.total_nodes_expanded,
                "duration": stats.duration_sec,
                "throughput_m_nps": stats.throughput_m_sps,
                "terminal_defect": final_defect,
                "archive_cells": stats.adaptive_reseed_count,
                "visited_unique_states": stats.total_nodes_expanded,
                "certificate_word": winning_word,
                "attractor_word": attractor_word,
                "native_cuda": True,
                "plateau_detected_steps": stats.plateau_detected_steps,
                "plateau_min_variance": stats.plateau_min_variance,
                "adaptive_reseed_count": stats.adaptive_reseed_count,
                "horizon_extended": bool(stats.horizon_extended),
            }
            return solved, winning_word, final_defect, meta_report
        finally:
            lib.serrex_cuda_swarm_destroy(ctx)

    def search(
        self,
        timeout: float = 30.0,
        console: Console | None = None,
    ) -> tuple[bool, list[int], float, dict[str, Any]]:
        """
        Executes the Cayley Graph Search loop.
        Expands tens of millions of nodes per second until goal discovery or search budget exhaustion.
        """
        cuda_lib = Path("build/lib/libserrex_cuda_swarm.so")
        if (
            self.device.type == "cuda"
            and cuda_lib.exists()
            and (
                (self.dim <= 16 and self.transform_type == TRANSFORM_LEFT_MULT)
                or (self.dim <= 8 and self.transform_type == TRANSFORM_CONJUGACY_PAIR)
            )
        ):
            try:
                return self._search_native_cuda(timeout=timeout, console=console)
            except Exception as e:
                if console is not None:
                    console.print(
                        f"  [yellow][warn][/yellow] Native CUDA swarm fallback to PyTorch: {e}"
                    )

        start_time = time.perf_counter()
        total_expansions = 0
        current_depth = 0
        solved = False
        winning_word: list[int] = []
        final_defect = self.best_defect

        if console is not None:
            name = self.spec_data.get("name", "serrex_problem")
            console.print(
                f"[bold cyan][cayley][/bold cyan] Launching Cayley-Graph Search Swarm on [bold green]{name}[/bold green] "
                f"(dim={self.dim}, beam={self.beam_width:,}, K={self.num_generators}, device=[magenta]{self.device.type}[/magenta])"
            )

        while current_depth < self.max_depth:
            iter_start = time.perf_counter()
            current_depth += 1

            batch_expansions = self.frontier_a.shape[0] * self.num_generators
            total_expansions += batch_expansions

            solved, winning_word, final_defect = self.step()
            elapsed = time.perf_counter() - start_time
            iter_time = max(time.perf_counter() - iter_start, 1e-6)
            rate_m = (batch_expansions / iter_time) / 1e6

            if console is not None:
                console.print(
                    f"  [cyan]Depth {current_depth:02d}[/cyan] | "
                    f"Defect: [{'bold green' if final_defect < 1e-4 else 'bold yellow'}]{final_defect:.6f}[/] | "
                    f"Frontier: {self.frontier_a.shape[0]:,} | "
                    f"Archive: {len(self.archive):,} cells | "
                    f"Throughput: [bold green]{rate_m:.1f}M NPS[/bold green] | "
                    f"Total: {total_expansions:,} nodes ({elapsed:.2f}s)"
                )

            if solved:
                break
            if elapsed >= timeout:
                break

        total_time = max(time.perf_counter() - start_time, 1e-6)
        overall_throughput_m = (total_expansions / total_time) / 1e6

        meta_report = {
            "solved": solved,
            "depth": current_depth,
            "total_nodes_expanded": total_expansions,
            "duration": total_time,
            "throughput_m_nps": overall_throughput_m,
            "terminal_defect": final_defect,
            "archive_cells": len(self.archive),
            "visited_unique_states": len(self.visited_hashes),
            "certificate_word": winning_word if solved else [],
            "attractor_word": winning_word if winning_word else [],
        }

        return solved, winning_word, final_defect, meta_report
