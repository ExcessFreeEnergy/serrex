import unittest
from pathlib import Path

import numpy as np

from serrex.compiler import load_json_spec
from serrex.preflight import (
    compute_cartan_distance,
    preflight_check,
)


class TestCartanDistance(unittest.TestCase):
    def test_identity_distance(self):
        """Cartan distance of Identity to Identity must be exactly 0."""
        eye = np.eye(8, dtype=np.float32)
        dist = compute_cartan_distance(eye)
        self.assertAlmostEqual(dist, 0.0, places=6)

    def test_orthogonal_invariance(self):
        """Cartan distance must be invariant under left and right SO(d) multiplications."""
        d = 4
        # Generate random matrix in SL(d, R)
        rng = np.random.default_rng(42)
        a = rng.standard_normal((d, d)).astype(np.float32)
        # Project to det=1
        det = np.linalg.det(a)
        a = a / (np.abs(det) ** (1.0 / d))

        # Generate orthogonal matrices
        q1, _ = np.linalg.qr(rng.standard_normal((d, d)))
        q2, _ = np.linalg.qr(rng.standard_normal((d, d)))

        d_orig = compute_cartan_distance(a)
        d_rot = compute_cartan_distance(q1 @ a @ q2)
        self.assertAlmostEqual(d_orig, d_rot, places=5)

    def test_inversion_symmetry(self):
        """d_Cartan(M^-1, I) == d_Cartan(M, I)."""
        d = 4
        rng = np.random.default_rng(123)
        diag = np.diag([2.0, 1.5, 1.0 / 1.5, 0.5]).astype(np.float32)
        q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        m = q @ diag @ q.T

        d_m = compute_cartan_distance(m)
        d_minv = compute_cartan_distance(np.linalg.inv(m))
        self.assertAlmostEqual(d_m, d_minv, places=5)

    def test_triangle_inequality(self):
        """Triangle inequality: d_Cartan(A @ B, I) <= d_Cartan(A, I) + d_Cartan(B, I)."""
        d = 4
        rng = np.random.default_rng(999)
        for _ in range(5):
            diag_a = np.diag(np.exp(rng.standard_normal(d) * 0.5)).astype(np.float32)
            diag_a /= np.prod(np.diag(diag_a)) ** (1.0 / d)
            qa, _ = np.linalg.qr(rng.standard_normal((d, d)))
            ma = qa @ diag_a @ qa.T

            diag_b = np.diag(np.exp(rng.standard_normal(d) * 0.5)).astype(np.float32)
            diag_b /= np.prod(np.diag(diag_b)) ** (1.0 / d)
            qb, _ = np.linalg.qr(rng.standard_normal((d, d)))
            mb = qb @ diag_b @ qb.T

            d_a = compute_cartan_distance(ma)
            d_b = compute_cartan_distance(mb)
            d_ab = compute_cartan_distance(ma @ mb)

            self.assertLessEqual(d_ab, d_a + d_b + 1e-5)

    def test_putnam_1986_b6_preflight(self):
        """Test exact Cartan geodesic computation on Putnam 1986 B6."""
        spec_path = Path("problems/putnam_1986_b6.json")
        if not spec_path.exists():
            self.skipTest(f"{spec_path} does not exist")

        spec = load_json_spec(spec_path)

        info = preflight_check(spec, requested_max_steps=16)
        self.assertTrue(info["is_group_element"])
        self.assertAlmostEqual(info["cartan_distance"], 2.1775, places=3)
        self.assertAlmostEqual(info["max_generator_capacity"], 0.9624, places=3)
        self.assertEqual(info["k_min"], 3)
        self.assertEqual(info["k_expected"], 5)
        self.assertFalse(info["warning"])
        self.assertEqual(info["effective_max_steps"], 16)

    def test_preflight_auto_scaling_trigger(self):
        """Preflight must warn and scale when requested max steps is shallower than k_min."""
        spec_path = Path("problems/putnam_1986_b6.json")
        if not spec_path.exists():
            self.skipTest(f"{spec_path} does not exist")

        spec = load_json_spec(spec_path)

        # Request max_steps=2 (shallower than k_min=3)
        info = preflight_check(spec, requested_max_steps=2)
        self.assertTrue(info["warning"])
        self.assertGreaterEqual(info["effective_max_steps"], info["k_expected"])
        self.assertEqual(info["effective_max_steps"], 5)

    def test_nilpotent_fallback(self):
        """Non-invertible / nilpotent matrix should gracefully fall back to k_min=1 without raising."""
        spec = {
            "name": "nilpotent_test",
            "active_dim": 4,
            "canonical_a": [
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
                [0, 0, 0, 0],
            ],
            "generators": [
                [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            ],
        }
        info = preflight_check(spec, requested_max_steps=10)
        self.assertFalse(info["is_group_element"])
        self.assertEqual(info["k_min"], 1)
        self.assertEqual(info["effective_max_steps"], 10)


if __name__ == "__main__":
    unittest.main()
