"""
Suite-wide integrity and mathematical consistency tests across all problems/*.json specs.
Ensures every specification loads cleanly, satisfies group/monoid inverse invariants,
matches its semantic dictionary, and avoids padded high-dimensional proxies.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from serrex.compiler import (
    ALGEBRA_GROUP,
    ALGEBRA_MAP,
    ALGEBRA_MONOID,
    LOSS_IMAGE_DEFECT,
    LOSS_MAP,
    LOSS_PAIRWISE_SYNCHRONIZING,
    NO_INVERSE,
    TRANSFORM_CONJUGACY_PAIR,
    TRANSFORM_DISCRETE_VECTOR,
    TRANSFORM_MAP,
    compile_problem_spec,
    load_json_spec,
)

PROB_DIR = Path(__file__).resolve().parents[1] / "problems"


class TestProblemSuiteIntegrity(unittest.TestCase):
    def test_problems_directory_nonempty(self):
        specs = sorted(PROB_DIR.glob("*.json"))
        self.assertGreaterEqual(len(specs), 50)

    def test_all_specs_algebraic_and_dictionary_integrity(self):
        for spec_path in sorted(PROB_DIR.glob("*.json")):
            with self.subTest(problem=spec_path.name):
                spec = load_json_spec(spec_path)
                dim = int(spec["active_dim"])
                tf = TRANSFORM_MAP[spec["transform_type"]]
                lm = LOSS_MAP[spec["loss_mode"]]
                alg = ALGEBRA_MAP[spec.get("algebra_type", "ALGEBRA_GROUP")]

                inv_table = spec["inverse_table"]
                sem = spec.get("semantic_dictionary", {})
                gm = sem.get("generator_meanings", {})
                self.assertTrue(sem.get("theorem_statement") or sem.get("statement"))

                if tf == TRANSFORM_DISCRETE_VECTOR and "generator_vectors" in spec:
                    vecs = spec["generator_vectors"]
                    k_cnt = len(vecs)
                    self.assertEqual(len(inv_table), k_cnt)
                    for k, v in enumerate(vecs):
                        self.assertEqual(len(v), dim)
                        self.assertTrue(all(0 <= int(x) < dim for x in v))
                        self.assertIn(f"G_{k}", gm)
                        inv_k = inv_table[k]
                        if alg == ALGEBRA_GROUP:
                            self.assertNotIn(inv_k, (NO_INVERSE, -1, None))
                            self.assertEqual(inv_table[inv_k], k)
                            comp = [vecs[k][vecs[inv_k][i]] for i in range(dim)]
                            self.assertEqual(comp, list(range(dim)))
                        elif inv_k not in (NO_INVERSE, -1, None):
                            comp = [vecs[k][vecs[inv_k][i]] for i in range(dim)]
                            self.assertEqual(comp, list(range(dim)))
                elif "generators" in spec:
                    gens = [np.asarray(g, dtype=np.float64) for g in spec["generators"]]
                    k_cnt = len(gens)
                    self.assertEqual(len(inv_table), k_cnt)
                    eye_d = np.eye(dim, dtype=np.float64)
                    for k, g in enumerate(gens):
                        self.assertEqual(g.shape, (dim, dim))
                        self.assertIn(f"G_{k}", gm)
                        inv_k = inv_table[k]
                        if alg == ALGEBRA_GROUP:
                            self.assertNotIn(inv_k, (NO_INVERSE, -1, None))
                            self.assertEqual(inv_table[inv_k], k)
                            self.assertGreater(abs(float(np.linalg.det(g))), 1e-6)
                            self.assertLess(float(np.max(np.abs(g @ gens[inv_k] - eye_d))), 1e-4)
                        elif inv_k not in (NO_INVERSE, -1, None):
                            self.assertLess(float(np.max(np.abs(g @ gens[inv_k] - eye_d))), 1e-4)

                # Enforce full active-dimension usage on >= 32-D matrix benchmarks
                if tf != TRANSFORM_DISCRETE_VECTOR and dim >= 32 and "canonical_a" in spec:
                    a0 = np.asarray(spec["canonical_a"], dtype=np.float64)
                    eye_d = np.eye(dim, dtype=np.float64)
                    nt_rows = sum(
                        not (
                            np.allclose(a0[i, :], eye_d[i, :])
                            and np.allclose(a0[:, i], eye_d[:, i])
                        )
                        for i in range(dim)
                    )
                    self.assertGreaterEqual(
                        nt_rows,
                        dim,
                        f"{spec_path.name} has padded trivial dimensions ({nt_rows}/{dim})",
                    )

                # Conjugacy pair requires non-zero canonical_a
                if tf == TRANSFORM_CONJUGACY_PAIR and "canonical_a" in spec:
                    a0 = np.asarray(spec["canonical_a"], dtype=np.float64)
                    self.assertGreater(float(np.sum(a0 * a0)), 1e-4)

                # Synchronizing and image-defect problems must declare ALGEBRA_MONOID
                if lm in (LOSS_PAIRWISE_SYNCHRONIZING, LOSS_IMAGE_DEFECT):
                    self.assertEqual(alg, ALGEBRA_MONOID)

                compiled = compile_problem_spec(spec_path, build_dir="build")
                self.assertEqual(compiled["active_dim"], dim)


if __name__ == "__main__":
    unittest.main()
