import unittest

import numpy as np

from serrex.preflight import compute_cartan_distance


class TestGeodesicLoss(unittest.TestCase):
    def test_polar_proxy_second_order_asymptotics(self):
        """
        Verify that 0.25 * ||M^T M - I||_F^2 converges to d_Cartan(M, I)^2 to second order as M -> I.
        For M = exp(eps * X) with X in sl(d, R) symmetric:
            d_Cartan^2 = eps^2 * ||X||_F^2 + O(eps^3)
            d_proxy^2  = 0.25 * ||exp(2 eps X) - I||_F^2 = eps^2 * ||X||_F^2 + O(eps^3)
        """
        d = 4
        rng = np.random.default_rng(42)
        # Symmetric trace-free generator in sl(d, R)
        x = rng.standard_normal((d, d)).astype(np.float32)
        x = 0.5 * (x + x.T)
        x -= np.trace(x) / d * np.eye(d, dtype=np.float32)

        eps_list = [1e-1, 1e-2, 1e-3, 1e-4]
        for eps in eps_list:
            # Matrix exponential
            m = np.eye(d, dtype=np.float32) + eps * x + 0.5 * (eps * x) @ (eps * x)

            d_cartan = compute_cartan_distance(m)
            d_cartan_sq = d_cartan**2

            mt_m = m.T @ m
            diff = mt_m - np.eye(d, dtype=np.float32)
            d_proxy_sq = 0.25 * np.sum(diff**2)

            relative_err = abs(d_proxy_sq - d_cartan_sq) / max(d_cartan_sq, 1e-12)
            # As eps -> 0, relative error should scale as O(eps)
            if eps <= 1e-2:
                self.assertLess(relative_err, 0.05)

    def test_orthogonal_matrix_zero_geodesic(self):
        """For any orthogonal matrix Q in SO(d), Q^T Q = I, so geodesic proxy must be 0."""
        d = 8
        rng = np.random.default_rng(77)
        q, _ = np.linalg.qr(rng.standard_normal((d, d)).astype(np.float32))

        mt_m = q.T @ q
        diff = mt_m - np.eye(d, dtype=np.float32)
        d_proxy_sq = 0.25 * np.sum(diff**2)
        self.assertAlmostEqual(d_proxy_sq, 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
