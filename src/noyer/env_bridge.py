"""
Noyer Vector Environment C Bridge:
Loads libnoyer.so via ctypes and provides zero-copy NumPy/PyTorch memory-mapped
buffers for high-throughput vectorized simulation (> 10M SPS) with Go-Explore
stepping-stone archive integration.
"""

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import torch


class NoyerVecEnv:
    """Zero-copy ctypes wrapper around libnoyer.so's OpenMP vector engine."""

    def __init__(
        self,
        num_envs: int = 1024,
        bin_path: str = "",
        num_threads: int = 16,
        so_path: str | None = None,
        enable_archive: bool = True,
        archive_reset_prob: float = 0.80,
        scaffolding_ratio: float = 0.0,
        geo_weight: float = 0.05,
    ):
        self.num_envs = num_envs
        self.bin_path = str(bin_path)
        self.num_threads = num_threads
        self.enable_archive = enable_archive
        self.archive_reset_prob = archive_reset_prob
        self.scaffolding_ratio = float(scaffolding_ratio)
        self.geo_weight = float(geo_weight)

        # Locate libnoyer.so
        if so_path is None:
            pkg_root = Path(__file__).resolve().parent.parent.parent
            candidates = [
                pkg_root / "build" / "lib" / "libnoyer.so",
                pkg_root / "lib" / "libnoyer.so",
                pkg_root / "bin" / "libnoyer.so",
            ]
            so_candidate = next((c for c in candidates if c.exists()), None)
            if so_candidate is None:
                raise FileNotFoundError(
                    f"Could not find libnoyer.so at {candidates[0]}. Run 'make' first."
                )
            so_path = str(so_candidate)

        self._lib = ctypes.CDLL(so_path)
        self._setup_function_signatures()

        # Initialize vector environment in C with Go-Explore archive support
        c_bin_path = self.bin_path.encode("utf-8")
        self._vec = self._lib.noyer_vec_create_ex(
            ctypes.c_int(num_envs),
            ctypes.c_char_p(c_bin_path),
            ctypes.c_int(num_threads),
            ctypes.c_bool(enable_archive),
            ctypes.c_float(archive_reset_prob),
        )
        if not self._vec:
            raise RuntimeError(f"Failed to create NoyerVec environment with {bin_path}")

        if self.scaffolding_ratio > 0.0:
            self._lib.noyer_vec_set_scaffolding_ratio(
                self._vec, ctypes.c_float(self.scaffolding_ratio)
            )

        if self.geo_weight >= 0.0:
            self._lib.noyer_vec_set_geo_weight(self._vec, ctypes.c_float(self.geo_weight))

        self.obs_size = self._lib.noyer_vec_get_obs_size(self._vec)
        self.dim = self._lib.noyer_vec_get_dim(self._vec)
        if self.dim > 16:
            self.close()
            raise ValueError(
                f"C backend canceled: problem dimension d={self.dim} exceeds maximum C dimension (16). "
                f"Anything with d > 16 must run on GPU using the CUDA backend."
            )
        if Path(self.bin_path).exists():
            try:
                with open(self.bin_path, "rb") as f:
                    hdr = f.read(16)
                    if len(hdr) >= 9 and hdr[8] > 15:
                        self.close()
                        raise ValueError(
                            f"C backend canceled: problem opcode count K={hdr[8]} exceeds maximum C opcodes (15). "
                            f"Problems with K > 15 must run using the CUDA backend."
                        )
            except (ValueError, RuntimeError):
                raise
            except Exception:
                pass
        self.max_tape_len = self._lib.noyer_vec_get_max_tape_len(self._vec)

        # Bind zero-copy numpy and PyTorch buffers
        self._bind_buffers()

    def _setup_function_signatures(self):
        c_void_p = ctypes.c_void_p
        c_int = ctypes.c_int
        c_float_p = ctypes.POINTER(ctypes.c_float)
        c_uint8_p = ctypes.POINTER(ctypes.c_uint8)
        c_int_p = ctypes.POINTER(ctypes.c_int)
        c_float = ctypes.c_float
        c_bool = ctypes.c_bool

        self._lib.noyer_vec_create.argtypes = [c_int, ctypes.c_char_p, c_int]
        self._lib.noyer_vec_create.restype = c_void_p

        self._lib.noyer_vec_create_ex.argtypes = [c_int, ctypes.c_char_p, c_int, c_bool, c_float]
        self._lib.noyer_vec_create_ex.restype = c_void_p

        self._lib.noyer_vec_reset.argtypes = [c_void_p]
        self._lib.noyer_vec_reset.restype = None

        self._lib.noyer_vec_step.argtypes = [c_void_p]
        self._lib.noyer_vec_step.restype = c_int

        self._lib.noyer_vec_destroy.argtypes = [c_void_p]
        self._lib.noyer_vec_destroy.restype = None

        self._lib.noyer_vec_get_obs.argtypes = [c_void_p]
        self._lib.noyer_vec_get_obs.restype = c_float_p

        self._lib.noyer_vec_get_actions.argtypes = [c_void_p]
        self._lib.noyer_vec_get_actions.restype = c_float_p

        self._lib.noyer_vec_get_rewards.argtypes = [c_void_p]
        self._lib.noyer_vec_get_rewards.restype = c_float_p

        self._lib.noyer_vec_get_terminals.argtypes = [c_void_p]
        self._lib.noyer_vec_get_terminals.restype = c_float_p

        self._lib.noyer_vec_get_wins.argtypes = [c_void_p]
        self._lib.noyer_vec_get_wins.restype = c_uint8_p

        self._lib.noyer_vec_get_win_tapes.argtypes = [c_void_p]
        self._lib.noyer_vec_get_win_tapes.restype = c_uint8_p

        self._lib.noyer_vec_get_win_tape_lens.argtypes = [c_void_p]
        self._lib.noyer_vec_get_win_tape_lens.restype = c_int_p

        self._lib.noyer_vec_get_obs_size.argtypes = [c_void_p]
        self._lib.noyer_vec_get_obs_size.restype = c_int

        self._lib.noyer_vec_get_dim.argtypes = [c_void_p]
        self._lib.noyer_vec_get_dim.restype = c_int

        self._lib.noyer_vec_get_num_envs.argtypes = [c_void_p]
        self._lib.noyer_vec_get_num_envs.restype = c_int

        self._lib.noyer_vec_get_min_loss.argtypes = [c_void_p]
        self._lib.noyer_vec_get_min_loss.restype = c_float

        self._lib.noyer_vec_get_avg_loss.argtypes = [c_void_p]
        self._lib.noyer_vec_get_avg_loss.restype = c_float

        self._lib.noyer_vec_get_archive_cells.argtypes = [c_void_p]
        self._lib.noyer_vec_get_archive_cells.restype = c_int

        self._lib.noyer_vec_get_archive_min_loss.argtypes = [c_void_p]
        self._lib.noyer_vec_get_archive_min_loss.restype = c_float

        self._lib.noyer_vec_get_max_tape_len.argtypes = [c_void_p]
        self._lib.noyer_vec_get_max_tape_len.restype = c_int

        self._lib.noyer_vec_check_local_attractor.argtypes = [
            c_void_p,
            c_float_p,
            c_float_p,
            ctypes.POINTER(c_float),
            ctypes.POINTER(c_float),
            c_uint8_p,
            c_int_p,
            c_int_p,
        ]
        self._lib.noyer_vec_check_local_attractor.restype = c_int

        self._lib.noyer_vec_penalize_attractor.argtypes = [c_void_p, c_int, c_int]
        self._lib.noyer_vec_penalize_attractor.restype = None

        self._lib.noyer_vec_set_scaffolding_ratio.argtypes = [c_void_p, c_float]
        self._lib.noyer_vec_set_scaffolding_ratio.restype = None

        self._lib.noyer_vec_set_geo_weight.argtypes = [c_void_p, c_float]
        self._lib.noyer_vec_set_geo_weight.restype = None

    def _bind_buffers(self):
        """Creates zero-copy NumPy arrays mapped to the C buffers."""
        obs_ptr = self._lib.noyer_vec_get_obs(self._vec)
        act_ptr = self._lib.noyer_vec_get_actions(self._vec)
        rew_ptr = self._lib.noyer_vec_get_rewards(self._vec)
        term_ptr = self._lib.noyer_vec_get_terminals(self._vec)
        win_ptr = self._lib.noyer_vec_get_wins(self._vec)
        tape_ptr = self._lib.noyer_vec_get_win_tapes(self._vec)
        tape_len_ptr = self._lib.noyer_vec_get_win_tape_lens(self._vec)

        self.np_obs = np.ctypeslib.as_array(obs_ptr, shape=(self.num_envs, self.obs_size))
        self.np_act = np.ctypeslib.as_array(act_ptr, shape=(self.num_envs,))
        self.np_rew = np.ctypeslib.as_array(rew_ptr, shape=(self.num_envs,))
        self.np_term = np.ctypeslib.as_array(term_ptr, shape=(self.num_envs,))
        self.np_win = np.ctypeslib.as_array(win_ptr, shape=(self.num_envs,))
        self.np_win_tapes = np.ctypeslib.as_array(
            tape_ptr, shape=(self.num_envs, self.max_tape_len)
        )
        self.np_win_tape_lens = np.ctypeslib.as_array(tape_len_ptr, shape=(self.num_envs,))

        # Zero-copy PyTorch tensor views
        self.obs_tensor = torch.from_numpy(self.np_obs)
        self.act_tensor = torch.from_numpy(self.np_act)
        self.rew_tensor = torch.from_numpy(self.np_rew)
        self.term_tensor = torch.from_numpy(self.np_term)

        # Register buffers as CUDA pinned memory for asynchronous DMA transfers
        self._pinned_ptrs = []
        if torch.cuda.is_available():
            try:
                cudart = torch.cuda.cudart()
                for ptr_val, size_bytes in [
                    (
                        ctypes.cast(obs_ptr, ctypes.c_void_p).value,
                        self.num_envs * self.obs_size * 4,
                    ),
                    (ctypes.cast(act_ptr, ctypes.c_void_p).value, self.num_envs * 4),
                    (ctypes.cast(rew_ptr, ctypes.c_void_p).value, self.num_envs * 4),
                    (ctypes.cast(term_ptr, ctypes.c_void_p).value, self.num_envs * 4),
                ]:
                    if ptr_val and size_bytes > 0:
                        res = cudart.cudaHostRegister(ptr_val, size_bytes, 0)
                        if res == 0:  # cudaSuccess
                            self._pinned_ptrs.append(ptr_val)
            except Exception:
                pass

    def reset(self):
        """Resets all environments in the vector."""
        self._lib.noyer_vec_reset(self._vec)
        return self.obs_tensor

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """
        Steps the vector environment with given action tensor.

        Args:
            actions: (num_envs,) tensor or array of integer action opcodes.

        Returns:
            Tuple of (obs, rew, term, any_win)
        """
        if isinstance(actions, torch.Tensor):
            self.act_tensor.copy_(actions.float())
        else:
            self.np_act[:] = actions

        any_win = self._lib.noyer_vec_step(self._vec)
        return self.obs_tensor, self.rew_tensor, self.term_tensor, any_win

    @property
    def min_loss(self) -> float:
        return float(self._lib.noyer_vec_get_min_loss(self._vec))

    @property
    def avg_loss(self) -> float:
        return float(self._lib.noyer_vec_get_avg_loss(self._vec))

    @property
    def archive_cells(self) -> int:
        return int(self._lib.noyer_vec_get_archive_cells(self._vec))

    @property
    def archive_min_loss(self) -> float:
        return float(self._lib.noyer_vec_get_archive_min_loss(self._vec))

    def get_first_winning_tape(self) -> list[int] | None:
        """Returns the action tape of the first winning environment, or None."""
        if self._vec is None or not hasattr(self, "np_win") or self.np_win is None:
            return None
        win_indices = np.where(self.np_win > 0)[0]
        if len(win_indices) == 0:
            return None
        idx = win_indices[0]
        length = int(self.np_win_tape_lens[idx])
        if length <= 0:
            return []
        tape = self.np_win_tapes[idx, :length].tolist()
        return [int(a) for a in tape]

    def get_best_archive_tape(self) -> list[int]:
        """Returns the action tape of the best archive cell or winning environment."""
        if self._vec is None:
            return []
        attractor = self.check_local_attractor()
        if attractor and attractor.get("tape"):
            return attractor["tape"]
        win = self.get_first_winning_tape()
        if win:
            return win
        return []

    def check_local_attractor(self) -> dict[str, Any] | None:
        """
        Sweeps 1-hop (15) and 2-hop (225) discrete neighbors around the best Go-Explore milestone
        to verify if it is an unshakeable discrete local attractor.
        """
        if self._vec is None:
            return None
        coeffs = self.dim * self.dim
        mat_a_buf = (ctypes.c_float * coeffs)()
        mat_b_buf = (ctypes.c_float * coeffs)()
        loss_val = ctypes.c_float()
        min_neighbor_loss = ctypes.c_float()
        tape_buf = (ctypes.c_uint8 * self.max_tape_len)()
        tape_len = ctypes.c_int()
        bin_idx = ctypes.c_int()

        ret = self._lib.noyer_vec_check_local_attractor(
            self._vec,
            mat_a_buf,
            mat_b_buf,
            ctypes.byref(loss_val),
            ctypes.byref(min_neighbor_loss),
            tape_buf,
            ctypes.byref(tape_len),
            ctypes.byref(bin_idx),
        )

        if ret == 0:
            return None

        mat_a = np.array(mat_a_buf, dtype=np.float32).reshape(self.dim, self.dim)
        mat_b = np.array(mat_b_buf, dtype=np.float32).reshape(self.dim, self.dim)
        t_len = tape_len.value
        tape = list(tape_buf[:t_len]) if t_len > 0 else []

        return {
            "is_attractor": True,
            "attractor_loss": float(loss_val.value),
            "min_neighbor_loss": float(min_neighbor_loss.value),
            "mat_a": mat_a,
            "mat_b": mat_b,
            "tape": [int(x) for x in tape],
            "tape_len": t_len,
            "bin_idx": int(bin_idx.value),
            "num_1hop_checked": 15,
            "num_2hop_checked": 225,
        }

    def penalize_attractor(self, bin_idx: int, penalty: int = 500):
        """Penalizes a stagnant attractor cell to force Go-Explore backtracking in roulette selection."""
        self._lib.noyer_vec_penalize_attractor(
            self._vec, ctypes.c_int(bin_idx), ctypes.c_int(penalty)
        )

    def close(self):
        """Frees all C buffers."""
        if hasattr(self, "_pinned_ptrs") and self._pinned_ptrs and torch.cuda.is_available():
            try:
                cudart = torch.cuda.cudart()
                for ptr_val in self._pinned_ptrs:
                    cudart.cudaHostUnregister(ptr_val)
                self._pinned_ptrs = []
            except Exception:
                pass

        if hasattr(self, "_vec") and self._vec:
            self._lib.noyer_vec_destroy(self._vec)
            self._vec = None
        self.np_obs = None
        self.np_act = None
        self.np_rew = None
        self.np_term = None
        self.np_win = None
        self.np_win_tapes = None
        self.np_win_tape_lens = None
        self.obs_tensor = None
        self.act_tensor = None
        self.rew_tensor = None
        self.term_tensor = None

    def __del__(self):
        self.close()
