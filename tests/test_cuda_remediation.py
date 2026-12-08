"""
Regression and correctness tests for Serrex CUDA remediation:
1. Multi-hop Go-Explore reseed DAG backtracking verified in float64.
2. Multi-environment (E > 1) concurrent solve consistency & portfolio diversity.
3. TRANSFORM_CONJUGACY_PAIR across d=8, d=16, and d=64 with non-zero B.
4. Loss parity with verifier.py for LOSS_SPECTRAL_DIAGONAL, LOSS_LIE_SOLVABILITY,
   and LOSS_SUBSPACE_CONTAINMENT (no false 0.0 solves).
5. Lagged event ring early termination and wall-clock timeout enforcement.
6. Re-entrant context reuse and target_vec_u8=NULL identity fallback.
7. Default serrex bench (-k 38) smoke test.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
import time
import unittest

import numpy as np
import torch

from serrex.cayley_search import (
    CayleySearchSwarm,
    _CudaProblemConfig,
    _CudaSwarmStats,
    _get_cuda_lib,
)
from serrex.compiler import (
    ALGEBRA_GROUP,
    ALGEBRA_MONOID,
    LOSS_DISCRETE_HAMMING,
    LOSS_LIE_SOLVABILITY,
    LOSS_SPECTRAL_DIAGONAL,
    LOSS_SUBSPACE_CONTAINMENT,
    NO_INVERSE,
    TRANSFORM_CONJUGACY_PAIR,
    TRANSFORM_DISCRETE_VECTOR,
    TRANSFORM_LEFT_MULT,
    compile_problem_spec,
    load_json_spec,
)
from serrex.verifier import verify_certificate


def _make_perm_matrix(dim: int, perm: list[int]) -> np.ndarray:
    m = np.zeros((dim, dim), dtype=np.float32)
    for col, row in enumerate(perm):
        m[row, col] = 1.0
    return m


def _build_conjugacy_generators(dim: int) -> tuple[list[np.ndarray], list[int]]:
    """Builds invertible shear/permutation generators with exact inverse table."""
    g0 = np.eye(dim, dtype=np.float32)

    g1 = np.eye(dim, dtype=np.float32)
    g1[0, 1] = 1.0
    g2 = np.eye(dim, dtype=np.float32)
    g2[0, 1] = -1.0

    # Cyclic shift on first 4 coordinates + inverse
    perm = list(range(dim))
    perm[0], perm[1], perm[2], perm[3] = 1, 2, 3, 0
    g3 = _make_perm_matrix(dim, perm)
    g4 = g3.T.copy()

    # Shear on (2, 3)
    g5 = np.eye(dim, dtype=np.float32)
    g5[2, 3] = 1.0
    g6 = np.eye(dim, dtype=np.float32)
    g6[2, 3] = -1.0

    return [g0, g1, g2, g3, g4, g5, g6], [0, 2, 1, 4, 3, 6, 5]


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class TestCudaRemediation(unittest.TestCase):
    def test_early_termination_node_count(self):
        """Shallow solve must stop early instead of queuing/counting all max_depth steps."""
        spec = compile_problem_spec("problems/putnam_1986_b6.json", build_dir="build")
        swarm = CayleySearchSwarm(spec_data=spec, beam_width=8192, max_depth=64)
        solved, word, defect, meta = swarm.search(timeout=10.0)
        self.assertTrue(solved)
        self.assertLess(defect, 1e-5)
        self.assertGreater(len(word), 0)
        self.assertLessEqual(meta["depth"], 6)
        self.assertLess(meta["total_nodes_expanded"], 1_000_000)

    def test_timeout_enforcement(self):
        """Hard search with short timeout must terminate promptly without blocking."""
        spec = load_json_spec("problems/cerny_conjecture_dim16.json")
        swarm = CayleySearchSwarm(spec_data=spec, beam_width=16384, max_depth=255, num_envs=4)
        t0 = time.perf_counter()
        _solved, _word, _defect, _meta = swarm.search(timeout=0.35)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 2.5, f"Search ignored timeout (elapsed={elapsed:.2f}s)")

    def test_multihop_reseed_backtracking_parity(self):
        """Stagnation reseeding & multi-env search must reconstruct verifier-consistent words."""
        spec = compile_problem_spec("problems/cerny_conjecture_dim8.json", build_dir="build")
        swarm = CayleySearchSwarm(
            spec_data=spec,
            beam_width=128,
            max_depth=64,
            archive_ratio=0.30,
            stagnation_limit=2,
            num_envs=4,
        )
        solved, word, defect, meta = swarm.search(timeout=10.0)
        self.assertTrue(solved, "Cerny dim=8 should solve even with narrow reseeded beam")
        self.assertGreater(len(word), 0)
        self.assertLess(defect, 1e-5)
        self.assertGreaterEqual(meta["winning_env_id"], 0)
        self.assertLess(meta["winning_env_id"], 4)

        rep = verify_certificate(spec, word)
        self.assertTrue(rep["solved"])
        self.assertLess(rep["terminal_defect"], 1e-5)

        # Also exercise reseeding on dim=16 Cerny with narrow beam (attractor word)
        spec16 = load_json_spec("problems/cerny_conjecture_dim16.json")
        swarm16 = CayleySearchSwarm(
            spec_data=spec16,
            beam_width=128,
            max_depth=40,
            archive_ratio=0.30,
            stagnation_limit=2,
            num_envs=2,
        )
        _s16, _w16, d16, meta16 = swarm16.search(timeout=5.0)
        self.assertGreater(meta16["adaptive_reseed_count"], 0)
        attractor = meta16["attractor_word"]
        self.assertGreater(len(attractor), 0)
        rep16 = verify_certificate(spec16, attractor)
        self.assertAlmostEqual(rep16["terminal_loss"], d16, delta=0.25)

    def test_conjugacy_pair_d8_d16_d64_spectral_and_lie(self):
        """CONJUGACY_PAIR for d=8, 16, 64 must not false-solve and must solve scrambled pairs."""
        for dim in (8, 16, 64):
            gens, inv_table = _build_conjugacy_generators(dim)

            # 1. Unsolvable skew-symmetric A (complex eigenvalues) must NOT false-solve at 0.0
            skew_a = np.eye(dim, dtype=np.float32)
            skew_a[0, 0] = 0.0
            skew_a[1, 1] = 0.0
            skew_a[0, 1] = -2.0
            skew_a[1, 0] = 2.0
            diag_b = np.diag(np.linspace(1.0, 2.0, dim, dtype=np.float32))
            unsolv_spec = {
                "name": f"test_unsolv_conj_d{dim}",
                "active_dim": dim,
                "algebra_type": ALGEBRA_GROUP,
                "transform_type": TRANSFORM_CONJUGACY_PAIR,
                "loss_mode": LOSS_SPECTRAL_DIAGONAL,
                "max_steps": 6,
                "canonical_a": skew_a.tolist(),
                "canonical_b": diag_b.tolist(),
                "generators": [g.tolist() for g in gens],
                "inverse_table": inv_table,
            }
            swarm_u = CayleySearchSwarm(spec_data=unsolv_spec, beam_width=64, max_depth=4)
            solved_u, _, defect_u, _ = swarm_u.search(timeout=5.0)
            self.assertFalse(solved_u, f"Skew-symmetric d={dim} must not falsely solve")
            self.assertGreater(defect_u, 1e-3)

            # 2. Solvable scrambled pair under LOSS_SPECTRAL_DIAGONAL (non-zero B)
            diag_a = np.diag(np.linspace(1.0, 2.0, dim, dtype=np.float32))
            # Scramble with G_3 followed by G_1: target restore is G_1^-1 then G_3^-1
            scram = gens[1] @ gens[3]
            scram_inv = np.linalg.inv(scram).astype(np.float32)
            init_a = scram @ diag_a @ scram_inv
            init_b = scram @ diag_b @ scram_inv

            solv_spec = {
                "name": f"test_solv_spectral_d{dim}",
                "active_dim": dim,
                "algebra_type": ALGEBRA_GROUP,
                "transform_type": TRANSFORM_CONJUGACY_PAIR,
                "loss_mode": LOSS_SPECTRAL_DIAGONAL,
                "max_steps": 6,
                "canonical_a": init_a.tolist(),
                "canonical_b": init_b.tolist(),
                "generators": [g.tolist() for g in gens],
                "inverse_table": inv_table,
            }
            swarm_s = CayleySearchSwarm(spec_data=solv_spec, beam_width=128, max_depth=6)
            solved_s, word_s, defect_s, _ = swarm_s.search(timeout=10.0)
            self.assertTrue(solved_s, f"Scrambled spectral d={dim} should solve")
            self.assertLess(defect_s, 1e-4)
            rep = verify_certificate(solv_spec, word_s)
            self.assertTrue(rep["solved"], f"Verifier failed for spectral d={dim}: {rep}")

            # 3. Solvable scrambled pair under LOSS_LIE_SOLVABILITY where A is upper-triangular
            #    but B has strictly lower-triangular entries until conjugated back!
            upper_a = np.eye(dim, dtype=np.float32)
            upper_b = np.eye(dim, dtype=np.float32)
            upper_b[0, 1] = 2.0
            # Conjugate ONLY via G_3 (permutes 0,1,2,3 -> puts subdiagonal entries in B!)
            g3_inv = gens[4]
            lie_a = gens[3] @ upper_a @ g3_inv
            lie_b = gens[3] @ upper_b @ g3_inv
            lie_spec = {
                "name": f"test_solv_lie_d{dim}",
                "active_dim": dim,
                "algebra_type": ALGEBRA_GROUP,
                "transform_type": TRANSFORM_CONJUGACY_PAIR,
                "loss_mode": LOSS_LIE_SOLVABILITY,
                "max_steps": 6,
                "canonical_a": lie_a.tolist(),
                "canonical_b": lie_b.tolist(),
                "generators": [g.tolist() for g in gens],
                "inverse_table": inv_table,
            }
            swarm_l = CayleySearchSwarm(spec_data=lie_spec, beam_width=64, max_depth=4)
            solved_l, word_l, defect_l, _ = swarm_l.search(timeout=10.0)
            self.assertTrue(solved_l, f"Scrambled Lie pair d={dim} should solve")
            self.assertLess(defect_l, 1e-4)
            rep_l = verify_certificate(lie_spec, word_l)
            self.assertTrue(rep_l["solved"], f"Verifier failed for Lie d={dim}: {rep_l}")

    def test_subspace_containment_parity(self):
        """LOSS_SUBSPACE_CONTAINMENT must enforce ||A - Pi*A||_F^2 / d == 0."""
        for dim in (8, 16):
            gens, inv_table = _build_conjugacy_generators(dim)
            pi = np.zeros((dim, dim), dtype=np.float32)
            for i in range(dim // 2):
                pi[i, i] = 1.0
            # Start with vector mass in row 3 (inside Pi), scrambled out by G_4 -> G_3 restores it
            target_a = np.zeros((dim, dim), dtype=np.float32)
            target_a[0, 0] = 1.0
            init_a = gens[4] @ target_a
            spec = {
                "name": f"test_subspace_d{dim}",
                "active_dim": dim,
                "algebra_type": ALGEBRA_GROUP,
                "transform_type": TRANSFORM_LEFT_MULT,
                "loss_mode": LOSS_SUBSPACE_CONTAINMENT,
                "max_steps": 5,
                "canonical_a": init_a.tolist(),
                "target_mask": pi.tolist(),
                "generators": [g.tolist() for g in gens],
                "inverse_table": inv_table,
            }
            swarm = CayleySearchSwarm(spec_data=spec, beam_width=64, max_depth=5)
            solved, word, defect, _ = swarm.search(timeout=5.0)
            self.assertTrue(solved, f"Subspace containment d={dim} should solve")
            self.assertLess(defect, 1e-5)
            rep = verify_certificate(spec, word)
            self.assertTrue(rep["solved"])

    def test_context_reuse_and_null_target_vec_fallback(self):
        """Calling serrex_cuda_swarm_search twice on one context & target_vec=NULL fallback."""
        lib = _get_cuda_lib()
        dim = 8
        k = 3
        g0 = np.arange(dim, dtype=np.uint8)
        g1 = np.array([1, 0, 2, 3, 4, 5, 6, 7], dtype=np.uint8)
        g2 = np.array([0, 2, 1, 3, 4, 5, 6, 7], dtype=np.uint8)
        init_vec = np.array([2, 0, 1, 3, 4, 5, 6, 7], dtype=np.uint8)
        gen_vecs = np.ascontiguousarray(np.stack([g0, g1, g2], axis=0), dtype=np.uint8)
        inv_table = np.array([0, 1, 2], dtype=np.int32)
        idem = np.array([1, 0, 0], dtype=np.uint8)

        cfg = _CudaProblemConfig()
        cfg.dim = dim
        cfg.num_generators = k
        cfg.transform_type = TRANSFORM_DISCRETE_VECTOR
        cfg.loss_mode = LOSS_DISCRETE_HAMMING
        cfg.algebra_type = ALGEBRA_MONOID
        cfg.target_rank = dim
        cfg.base_norm = float(dim)
        cfg.inverse_table = inv_table.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        cfg.idempotent_mask = idem.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        cfg.init_vec_u8 = init_vec.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        cfg.gen_vecs_u8 = gen_vecs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        cfg.target_vec_u8 = None  # Tests identity fallback
        cfg.num_envs = 2
        cfg.archive_ratio = 0.20
        cfg.stagnation_limit = 3

        ctx = lib.serrex_cuda_swarm_create(ctypes.byref(cfg), 64, 8, 1e-3, 1e-6)
        self.assertIsNotNone(ctx)
        try:
            for _run in range(2):
                out_word = (ctypes.c_int * 32)()
                stats = _CudaSwarmStats()
                res = lib.serrex_cuda_swarm_search(ctx, 8, 5.0, out_word, 32, ctypes.byref(stats))
                self.assertEqual(res, 1)
                self.assertEqual(stats.min_defect, 0.0)
                self.assertGreater(stats.winning_word_len, 0)
                # Replay word on init_vec to confirm it reaches identity [0..7]
                cur = init_vec.copy()
                for op in out_word[: stats.winning_word_len]:
                    self.assertNotEqual(op, NO_INVERSE)
                    cur = gen_vecs[op][cur]
                self.assertTrue(np.array_equal(cur, np.arange(dim, dtype=np.uint8)))
        finally:
            lib.serrex_cuda_swarm_destroy(ctx)

    def test_segmented_sort_many_envs_vector(self):
        """E > 16 path must exercise set_segment_offsets_kernel and DeviceSegmentedRadixSort."""
        spec = compile_problem_spec("problems/cerny_conjecture_dim8.json", build_dir="build")
        swarm = CayleySearchSwarm(
            spec_data=spec,
            beam_width=128,
            max_depth=64,
            num_envs=20,
        )
        solved, word, defect, meta = swarm.search(timeout=10.0)
        self.assertTrue(solved, "Cerny dim=8 should solve with E=20 segmented sort")
        self.assertEqual(meta["num_envs"], 20)
        self.assertGreaterEqual(meta["winning_env_id"], 0)
        self.assertLess(meta["winning_env_id"], 20)
        self.assertLess(defect, 1e-5)
        rep = verify_certificate(spec, word)
        self.assertTrue(rep["solved"])

    def test_default_serrex_bench_smoke(self):
        """Default serrex bench (K=38 generators) must succeed without MAX_GENS rejection."""
        proc = subprocess.run(
            [sys.executable, "-m", "serrex.cli", "bench", "--beam-width", "2048", "--steps", "5"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"serrex bench failed:\n{proc.stdout}\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
