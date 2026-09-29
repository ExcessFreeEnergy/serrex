"""
Noyer Vector Environment C Bridge:
Loads libnoyer.so via ctypes and provides zero-copy NumPy/PyTorch memory-mapped
buffers for high-throughput vectorized simulation (> 10M SPS) with Go-Explore
stepping-stone archive integration.
"""

import ctypes
import os
import sys
from pathlib import Path
from typing import Optional, Tuple, List
import numpy as np
import torch


class NoyerVecEnv:
    """Zero-copy ctypes wrapper around libnoyer.so's OpenMP vector engine."""

    def __init__(
        self,
        num_envs: int = 1024,
        bin_path: str = "",
        num_threads: int = 16,
        so_path: Optional[str] = None,
        enable_archive: bool = True,
        archive_reset_prob: float = 0.80
    ):
        self.num_envs = num_envs
        self.bin_path = str(bin_path)
        self.num_threads = num_threads
        self.enable_archive = enable_archive
        self.archive_reset_prob = archive_reset_prob

        # Locate libnoyer.so
        if so_path is None:
            pkg_root = Path(__file__).resolve().parent.parent.parent
            so_candidate = pkg_root / "bin" / "libnoyer.so"
            if not so_candidate.exists():
                raise FileNotFoundError(
                    f"Could not find libnoyer.so at {so_candidate}. Run 'make' first."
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
            ctypes.c_float(archive_reset_prob)
        )
        if not self._vec:
            raise RuntimeError(f"Failed to create NoyerVec environment with {bin_path}")

        self.obs_size = self._lib.noyer_vec_get_obs_size(self._vec)
        self.dim = self._lib.noyer_vec_get_dim(self._vec)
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
        self.np_win_tapes = np.ctypeslib.as_array(tape_ptr, shape=(self.num_envs, self.max_tape_len))
        self.np_win_tape_lens = np.ctypeslib.as_array(tape_len_ptr, shape=(self.num_envs,))

        # Zero-copy PyTorch tensor views
        self.obs_tensor = torch.from_numpy(self.np_obs)
        self.act_tensor = torch.from_numpy(self.np_act)
        self.rew_tensor = torch.from_numpy(self.np_rew)
        self.term_tensor = torch.from_numpy(self.np_term)

    def reset(self):
        """Resets all environments in the vector."""
        self._lib.noyer_vec_reset(self._vec)
        return self.obs_tensor

    def step(self, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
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

    def get_first_winning_tape(self) -> Optional[List[int]]:
        """Returns the action tape of the first winning environment, or None."""
        win_indices = np.where(self.np_win > 0)[0]
        if len(win_indices) == 0:
            return None
        idx = win_indices[0]
        length = int(self.np_win_tape_lens[idx])
        if length <= 0:
            return []
        tape = self.np_win_tapes[idx, :length].tolist()
        return [int(a) for a in tape]

    def close(self):
        """Frees all C buffers."""
        if hasattr(self, "_vec") and self._vec:
            self._lib.noyer_vec_destroy(self._vec)
            self._vec = None

    def __del__(self):
        self.close()
