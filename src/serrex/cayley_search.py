"""
Native CUDA Cayley-Graph Test-Time Search Swarm:
Ultra-high-throughput test-time search over Cayley graphs Gamma(G, S) and digraphs Gamma(M, S).
Uses batched Tensor Core GEMM expansions, discretized random projection hashing,
Go-Explore stepping-stone archives, and host-offloaded backtracking.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rich.console import Console

from serrex.compiler import (
    ALGEBRA_GROUP,
    ALGEBRA_MAP,
    LOSS_MAP,
    TRANSFORM_CONJUGACY_PAIR,
    TRANSFORM_DISCRETE_VECTOR,
    TRANSFORM_MAP,
    build_solvable_isa,
    build_symplectic_isa,
)


class _CudaProblemConfig(ctypes.Structure):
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
        ("init_vec_u8", ctypes.POINTER(ctypes.c_uint8)),
        ("gen_vecs_u8", ctypes.POINTER(ctypes.c_uint8)),
        ("init_vec_u16", ctypes.POINTER(ctypes.c_uint16)),
        ("gen_vecs_u16", ctypes.POINTER(ctypes.c_uint16)),
        ("target_vec_u8", ctypes.POINTER(ctypes.c_uint8)),
        ("target_vec_u16", ctypes.POINTER(ctypes.c_uint16)),
        ("num_envs", ctypes.c_int),
        ("archive_ratio", ctypes.c_float),
        ("stagnation_limit", ctypes.c_int),
    ]


class _CudaSwarmStats(ctypes.Structure):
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
        ("stratum_flushes", ctypes.c_int),
        ("num_envs", ctypes.c_int),
        ("winning_env_id", ctypes.c_int),
    ]


_CUDA_LIB: ctypes.CDLL | None = None
_DEFAULT_CUDA_LIB_PATH = (
    Path(__file__).resolve().parents[2] / "build" / "lib" / "libserrex_cuda_swarm.so"
)


def _get_cuda_lib() -> ctypes.CDLL:
    """Loads and caches the native CUDA swarm shared library with configured ctypes signatures."""
    global _CUDA_LIB
    if _CUDA_LIB is not None:
        return _CUDA_LIB

    lib_path = _DEFAULT_CUDA_LIB_PATH
    if not lib_path.exists():
        cwd_fallback = Path("build/lib/libserrex_cuda_swarm.so").resolve()
        if cwd_fallback.exists():
            lib_path = cwd_fallback
        else:
            raise RuntimeError(
                f"Serrex native CUDA library not found at '{lib_path}'. Run 'make cuda_swarm' first."
            )

    lib = ctypes.CDLL(str(lib_path))
    lib.serrex_cuda_swarm_create.argtypes = [
        ctypes.POINTER(_CudaProblemConfig),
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
        ctypes.c_int,
        ctypes.POINTER(_CudaSwarmStats),
    ]
    lib.serrex_cuda_swarm_search.restype = ctypes.c_int

    lib.serrex_cuda_swarm_auto_scale.argtypes = [
        ctypes.POINTER(_CudaProblemConfig),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.serrex_cuda_swarm_auto_scale.restype = ctypes.c_int

    lib.serrex_cuda_swarm_destroy.argtypes = [ctypes.c_void_p]
    lib.serrex_cuda_swarm_destroy.restype = None

    _CUDA_LIB = lib
    return lib


class CayleySearchSwarm:
    """
    High-performance GPU Cayley Graph Search Engine.
    Navigates Lie group and semigroup representations with tens of millions of expansions/sec.
    """

    def __init__(
        self,
        spec_data: dict[str, Any],
        beam_width: int = 131072,
        max_depth: int = 64,
        device: str | torch.device | None = None,
        hash_delta: float = 1e-3,
        solve_threshold: float = 1e-6,
        archive_ratio: float = 0.20,
        stagnation_limit: int = 3,
        num_envs: int = 1,
        auto_scale: bool = False,
        **_kwargs,
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device

        self.spec_data = spec_data
        self.dim = int(spec_data.get("active_dim", spec_data.get("dim", 8)))
        self.num_envs = max(1, int(num_envs))
        self.auto_scale = bool(auto_scale)
        raw_beam = int(beam_width)
        if self.dim > 16:
            max_vram_beam = max(1024, int(131072 * (16.0 / self.dim) ** 2))
            self.beam_width = min(raw_beam, max_vram_beam)
        else:
            self.beam_width = raw_beam
        self.max_depth = int(max_depth)
        self.hash_delta = float(hash_delta)
        self.solve_threshold = float(solve_threshold)
        self.archive_ratio = float(archive_ratio)
        self.stagnation_limit = int(stagnation_limit)

        # Parse problem specification using canonical compiler maps
        self.transform_type = TRANSFORM_MAP.get(
            spec_data.get("transform_type", TRANSFORM_CONJUGACY_PAIR), TRANSFORM_CONJUGACY_PAIR
        )
        loss_mode_raw = spec_data.get("loss_mode", 0)
        self.loss_mode = LOSS_MAP.get(loss_mode_raw, loss_mode_raw)
        algebra_raw = spec_data.get("algebra_type", 0)
        self.algebra_type = ALGEBRA_MAP.get(algebra_raw, ALGEBRA_GROUP)
        self.target_rank = int(spec_data.get("target_rank", self.dim))

        # Ground state initial matrices (preallocate contiguous flat arrays for ctypes)
        if "canonical_a" in spec_data:
            self.init_a_np = np.ascontiguousarray(
                spec_data["canonical_a"], dtype=np.float32
            ).reshape(self.dim, self.dim)
        elif "canonical_vector" in spec_data:
            a0 = np.zeros((self.dim, self.dim), dtype=np.float32)
            for x, dst in enumerate(spec_data["canonical_vector"]):
                a0[int(dst), x] = 1.0
            self.init_a_np = np.ascontiguousarray(a0, dtype=np.float32)
        else:
            self.init_a_np = np.eye(self.dim, dtype=np.float32)

        self.init_b_np = np.ascontiguousarray(
            spec_data.get("canonical_b", np.zeros((self.dim, self.dim))), dtype=np.float32
        ).reshape(self.dim, self.dim)

        if "target_mask" in spec_data:
            self.target_mask_np = np.ascontiguousarray(
                spec_data["target_mask"], dtype=np.float32
            ).reshape(self.dim, self.dim)
        elif "target_vector" in spec_data:
            t = np.zeros((self.dim, self.dim), dtype=np.float32)
            for x, dst in enumerate(spec_data["target_vector"]):
                t[int(dst), x] = 1.0
            self.target_mask_np = np.ascontiguousarray(t, dtype=np.float32)
        else:
            self.target_mask_np = np.eye(self.dim, dtype=np.float32)

        self.base_norm = float(np.sum(self.init_a_np**2) + np.sum(self.init_b_np**2))
        if self.base_norm < 1e-4:
            self.base_norm = float(self.dim)

        # Load generators and inverse pairing
        if "generators" in spec_data:
            raw_gens = spec_data["generators"]
        elif "generator_vectors" in spec_data:
            raw_gens = []
            for g_vec in spec_data["generator_vectors"]:
                m = np.zeros((self.dim, self.dim), dtype=np.float32)
                for x, dst in enumerate(g_vec):
                    m[int(dst), x] = 1.0
                raw_gens.append(m)
        else:
            if self.transform_type == TRANSFORM_CONJUGACY_PAIR:
                raw_gens = build_solvable_isa(self.dim)
            else:
                raw_gens = build_symplectic_isa(self.dim)

        self.num_generators = len(raw_gens)
        gens_list = [
            np.ascontiguousarray(g, dtype=np.float32).reshape(self.dim, self.dim) for g in raw_gens
        ]
        self.gens_np = np.ascontiguousarray(np.stack(gens_list, axis=0), dtype=np.float32)

        # Extract or auto-detect discrete transition vectors if applicable
        self.init_vec_np = None
        self.gen_vecs_np = None
        self.target_vec_np = None
        vec_dtype = np.uint8 if self.dim <= 256 else np.uint16
        if "canonical_vector" in spec_data:
            self.init_vec_np = np.ascontiguousarray(spec_data["canonical_vector"], dtype=vec_dtype)
        if "target_vector" in spec_data:
            self.target_vec_np = np.ascontiguousarray(spec_data["target_vector"], dtype=vec_dtype)
        if "generator_vectors" in spec_data:
            self.gen_vecs_np = np.ascontiguousarray(spec_data["generator_vectors"], dtype=vec_dtype)

        if (
            self.target_vec_np is None
            and self.target_mask_np is not None
            and np.max(self.target_mask_np) > 0.5
        ):
            self.target_vec_np = np.ascontiguousarray(
                np.argmax(self.target_mask_np, axis=0).astype(vec_dtype)
            )

        if self.gen_vecs_np is None and self.transform_type == TRANSFORM_DISCRETE_VECTOR:
            vecs = []
            for g in gens_list:
                g_v = np.argmax(g, axis=0).astype(vec_dtype)
                vecs.append(g_v)
            self.gen_vecs_np = np.ascontiguousarray(np.stack(vecs, axis=0), dtype=vec_dtype)
            if self.init_vec_np is None:
                if self.init_a_np is not None and np.max(self.init_a_np) > 0.5:
                    self.init_vec_np = np.ascontiguousarray(
                        np.argmax(self.init_a_np, axis=0).astype(vec_dtype)
                    )
                else:
                    self.init_vec_np = np.arange(self.dim, dtype=vec_dtype)

        # Inverses
        raw_inv = spec_data.get("inverse_table", [0] * self.num_generators)
        self.inv_table_np = np.ascontiguousarray(raw_inv, dtype=np.int32)

        # Idempotent mask
        if self.transform_type == TRANSFORM_DISCRETE_VECTOR and self.gen_vecs_np is not None:
            idempotent_list = [bool(np.all(g_v[g_v] == g_v)) for g_v in self.gen_vecs_np]
        else:
            idempotent_list = [bool(float(np.max(np.abs(g @ g - g))) < 1e-4) for g in gens_list]
        self.idempotent_np = np.ascontiguousarray(idempotent_list, dtype=np.uint8)
        self._idempotent_list = idempotent_list

        # Lazy PyTorch tensor caches (avoid creating a PyTorch CUDA context on native CUDA runs)
        self.hash_m = 16
        self._generators_t: torch.Tensor | None = None
        self._init_a_t: torch.Tensor | None = None
        self._init_b_t: torch.Tensor | None = None
        self._target_mask_t: torch.Tensor | None = None
        self._inv_table_t: torch.Tensor | None = None
        self._idempotent_mask_t: torch.Tensor | None = None
        self._proj_matrix_t: torch.Tensor | None = None
        self._hash_primes_t: torch.Tensor | None = None

    @property
    def generators(self) -> torch.Tensor:
        if self._generators_t is None:
            self._generators_t = torch.tensor(self.gens_np, device=self.device, dtype=torch.float32)
        return self._generators_t

    @property
    def init_a(self) -> torch.Tensor:
        if self._init_a_t is None:
            self._init_a_t = torch.tensor(self.init_a_np, device=self.device, dtype=torch.float32)
        return self._init_a_t

    @property
    def init_b(self) -> torch.Tensor:
        if self._init_b_t is None:
            self._init_b_t = torch.tensor(self.init_b_np, device=self.device, dtype=torch.float32)
        return self._init_b_t

    @property
    def target_mask(self) -> torch.Tensor:
        if self._target_mask_t is None:
            self._target_mask_t = torch.tensor(
                self.target_mask_np, device=self.device, dtype=torch.float32
            )
        return self._target_mask_t

    @property
    def inv_table(self) -> torch.Tensor:
        if self._inv_table_t is None:
            self._inv_table_t = torch.tensor(
                self.inv_table_np, device=self.device, dtype=torch.long
            )
        return self._inv_table_t

    @property
    def idempotent_mask(self) -> torch.Tensor:
        if self._idempotent_mask_t is None:
            self._idempotent_mask_t = torch.tensor(
                self._idempotent_list, device=self.device, dtype=torch.bool
            )
        return self._idempotent_mask_t

    @property
    def proj_matrix(self) -> torch.Tensor:
        if self._proj_matrix_t is None:
            g_rng = torch.Generator(device="cpu").manual_seed(42)
            r_cpu = torch.randn(
                (self.hash_m, self.dim * self.dim), generator=g_rng, dtype=torch.float32
            )
            r_cpu = r_cpu / torch.norm(r_cpu, dim=-1, keepdim=True).clamp_min(1e-6)
            self._proj_matrix_t = r_cpu.to(self.device)
        return self._proj_matrix_t

    @property
    def hash_primes(self) -> torch.Tensor:
        if self._hash_primes_t is None:
            self._hash_primes_t = torch.tensor(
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
        return self._hash_primes_t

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

        proj = torch.matmul(flat, self.proj_matrix.T)
        z = torch.round(proj / self.hash_delta).to(torch.int64)
        h = torch.sum(z * self.hash_primes.unsqueeze(0), dim=-1)
        return h

    def _search_native_cuda(
        self,
        timeout: float = 30.0,
        console: Console | None = None,
    ) -> tuple[bool, list[int], float, dict[str, Any]]:
        lib = _get_cuda_lib()

        # Prepare contiguous numpy arrays and keep references alive
        cfg = _CudaProblemConfig()
        cfg.dim = self.dim
        cfg.num_generators = self.num_generators
        cfg.transform_type = self.transform_type
        cfg.loss_mode = self.loss_mode
        cfg.algebra_type = self.algebra_type
        cfg.target_rank = self.target_rank
        cfg.base_norm = self.base_norm
        cfg.init_a = self.init_a_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        cfg.init_b = self.init_b_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        cfg.target_mask = self.target_mask_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        cfg.generators = self.gens_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        cfg.gen_invs = None
        cfg.inverse_table = self.inv_table_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        cfg.idempotent_mask = self.idempotent_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        if self.init_vec_np is not None and self.gen_vecs_np is not None:
            if self.dim <= 256:
                cfg.init_vec_u8 = self.init_vec_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                cfg.gen_vecs_u8 = self.gen_vecs_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                cfg.init_vec_u16 = None
                cfg.gen_vecs_u16 = None
            else:
                cfg.init_vec_u8 = None
                cfg.gen_vecs_u8 = None
                cfg.init_vec_u16 = self.init_vec_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
                cfg.gen_vecs_u16 = self.gen_vecs_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        else:
            cfg.init_vec_u8 = None
            cfg.gen_vecs_u8 = None
            cfg.init_vec_u16 = None
            cfg.gen_vecs_u16 = None

        if self.target_vec_np is not None:
            if self.dim <= 256:
                cfg.target_vec_u8 = self.target_vec_np.ctypes.data_as(
                    ctypes.POINTER(ctypes.c_uint8)
                )
                cfg.target_vec_u16 = None
            else:
                cfg.target_vec_u8 = None
                cfg.target_vec_u16 = self.target_vec_np.ctypes.data_as(
                    ctypes.POINTER(ctypes.c_uint16)
                )
        else:
            cfg.target_vec_u8 = None
            cfg.target_vec_u16 = None

        cfg.num_envs = self.num_envs
        cfg.archive_ratio = self.archive_ratio
        cfg.stagnation_limit = self.stagnation_limit

        if self.auto_scale:
            out_e = ctypes.c_int(self.num_envs)
            out_b = ctypes.c_int(self.beam_width)
            ret = lib.serrex_cuda_swarm_auto_scale(
                ctypes.byref(cfg),
                self.max_depth,
                ctypes.byref(out_e),
                ctypes.byref(out_b),
            )
            if ret == 0:
                self.num_envs = out_e.value
                self.beam_width = out_b.value
                cfg.num_envs = self.num_envs

        if console is not None:
            name = self.spec_data.get("name", "serrex_problem")
            engine_str = (
                "Warp-Cooperative Transition Vectors"
                if self.transform_type == TRANSFORM_DISCRETE_VECTOR
                else (
                    "Warp-Cooperative Matrix FP32"
                    if self.dim in (8, 16)
                    else "cuBLAS Batched Matrix FP32"
                )
            )
            console.print(
                f"[bold cyan][cayley-cuda][/bold cyan] Launching 100% Native CUDA Swarm on [bold green]{name}[/bold green] "
                f"(dim={self.dim}, beam={self.beam_width:,}, envs={self.num_envs}, K={self.num_generators}, engine=[bold magenta]{engine_str}[/bold magenta])"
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
            stats = _CudaSwarmStats()

            res = lib.serrex_cuda_swarm_search(
                ctx,
                self.max_depth,
                float(timeout),
                out_word,
                alloc_word_capacity,
                ctypes.byref(stats),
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
                if stats.num_envs > 1:
                    console.print(
                        f"  [cyan]Parallel Environments[/cyan] | Envs: [bold green]{stats.num_envs}[/bold green] | "
                        f"Winning Env ID: [bold magenta]{stats.winning_env_id}[/bold magenta]"
                    )
                if stats.plateau_detected_steps > 0 or stats.stratum_flushes > 0:
                    ext_str = " (Extended 1.5x)" if stats.horizon_extended else ""
                    flush_str = (
                        f" | Stratum Flushes: [bold green]{stats.stratum_flushes}[/bold green]"
                        if stats.stratum_flushes > 0
                        else ""
                    )
                    console.print(
                        f"  [yellow]Dynamic Plateau Controller[/yellow] | "
                        f"Plateau Steps: [bold magenta]{stats.plateau_detected_steps}[/bold magenta] | "
                        f"Min Variance: {stats.plateau_min_variance:.2e} | "
                        f"Go-Explore Reseed: [bold cyan]{stats.adaptive_reseed_count:,}[/bold cyan] states{ext_str}{flush_str}"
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
                "stratum_flushes": stats.stratum_flushes,
                "num_envs": stats.num_envs,
                "winning_env_id": stats.winning_env_id,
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
        Executes the Cayley Graph Search loop exclusively on the Native CUDA Swarm.
        Expands hundreds of millions of nodes per second until goal discovery or search budget exhaustion.
        """
        if self.device.type != "cuda":
            raise RuntimeError(
                "CayleySearchSwarm requires a CUDA-enabled GPU. Python CPU search is disabled."
            )
        _get_cuda_lib()
        return self._search_native_cuda(timeout=timeout, console=console)
