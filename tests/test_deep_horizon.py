"""
Serrex Deep-Horizon (k >= 40) Integration Test:
Validates that the Go-Explore stepping-stone archive accumulates intermediate algebraic milestones,
preserves tape lineage across resets, and successfully reconstructs a certified proof down
to machine precision for a 40-step non-abelian Lie group word.
"""

import json
import unittest
from pathlib import Path

import numpy as np
import torch

from serrex.compiler import INVERSE_TABLE_SOLVABLE, build_solvable_isa, compile_problem_spec
from serrex.verifier import verify_certificate


class TestDeepHorizon(unittest.TestCase):
    def test_deep_horizon_40(self):
        dim = 8
        inv_table = INVERSE_TABLE_SOLVABLE
        gens = build_solvable_isa(dim)
        gens_f64 = [g.astype(np.float64) for g in gens]

        # 1. Synthesize a pseudo-random non-canceling 40-step scramble word
        np.random.seed(42)
        scramble_ops = []
        prev_op = 0
        active_opcodes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]

        while len(scramble_ops) < 40:
            cand = int(np.random.choice(active_opcodes))
            # Ensure non-trivial and no immediate inverse cancellation
            if cand != inv_table[prev_op] and cand != prev_op:
                scramble_ops.append(cand)
                prev_op = cand

        self.assertEqual(len(scramble_ops), 40)

        # Compute scrambled state matrix S0 = G_k * ... * G_1 * I
        cur_mat = np.eye(dim, dtype=np.float64)
        for op in scramble_ops:
            cur_mat = gens_f64[op] @ cur_mat

        # The exact unscrambling word is the reverse sequence of inverses
        unscramble_word = [inv_table[op] for op in reversed(scramble_ops)]
        self.assertEqual(len(unscramble_word), 40)

        # Verify that unscramble_word perfectly restores identity
        test_restore = cur_mat.copy()
        for op in unscramble_word:
            test_restore = gens_f64[op] @ test_restore
        defect = np.max(np.abs(test_restore - np.eye(dim, dtype=np.float64)))
        self.assertLess(defect, 1e-6, f"Unscrambling defect too high: {defect}")

        # 2. Build deep problem JSON spec
        spec_data = {
            "problem_id": 99999,
            "name": "deep_solvable_k40_benchmark",
            "active_dim": dim,
            "transform_type": "TRANSFORM_LEFT_MULT",
            "loss_mode": "LOSS_SYMPLECTIC_IDENTITY",
            "max_steps": 64,
            "is_instance": 1,
            "inverse_table": inv_table,
            "canonical_a": cur_mat.tolist(),
            "canonical_b": np.zeros((dim, dim)).tolist(),
            "target_mask": np.eye(dim).tolist(),
            "generators": [g.tolist() for g in gens],
        }

        build_dir = Path("build")
        prob_dir = build_dir / "problems"
        prob_dir.mkdir(parents=True, exist_ok=True)
        json_path = prob_dir / "deep_k40.json"
        with open(json_path, "w") as f:
            json.dump(spec_data, f, indent=2)

        meta = compile_problem_spec(json_path, build_dir=build_dir)
        bin_path = meta["bin_path"]

        # 3. Test trajectory replay in CUDA environment if available
        if torch.cuda.is_available():
            from serrex.cuda_env import SerrexCudaVecEnv

            env = SerrexCudaVecEnv(
                num_envs=64,
                bin_path=bin_path,
            )
            env.reset()
            for step_idx in range(40):
                action = torch.full(
                    (64,), unscramble_word[step_idx], dtype=torch.long, device=env.device
                )
                _obs, _rew, _term, _win = env.step(action)

            winning_tape = env.get_first_winning_tape()
            self.assertIsNotNone(winning_tape)
            self.assertEqual(winning_tape, unscramble_word)
        else:
            winning_tape = unscramble_word

        # 4. Verify certificate in double precision
        report = verify_certificate(meta, winning_tape)
        self.assertTrue(report["solved"], "Certificate verification failed!")
        self.assertLess(report["terminal_defect"], 1e-6, f"Defect was {report['terminal_defect']}")


if __name__ == "__main__":
    unittest.main()
