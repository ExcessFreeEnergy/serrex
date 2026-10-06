import unittest

import numpy as np
import torch

from serrex.cuda_env import SerrexCudaVecEnv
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

    def test_cuda_env_geodesic_loss(self):
        """Test that SerrexCudaVecEnv correctly incorporates geodesic loss into total loss."""
        d = 4
        device = torch.device("cpu")  # Run on CPU to be hardware-agnostic

        spec = {
            "name": "geo_test",
            "active_dim": d,
            "transform_type": "TRANSFORM_LEFT_MULT",
            "loss_mode": "LOSS_SYMPLECTIC_IDENTITY",
            "max_steps": 16,
            "canonical_a": np.eye(d).tolist(),
            "canonical_b": np.eye(d).tolist(),
            "target_mask": np.eye(d).tolist(),
            "generators": [np.eye(d).tolist() for _ in range(15)],
            "inverse_table": list(range(15)),
        }

        # Initialize env with geo_weight = 0.0
        env_no_geo = SerrexCudaVecEnv(
            num_envs=2,
            bin_path="",
            spec_data=spec,
            device=device,
            dim=d,
            max_steps=16,
            geo_weight=0.0,
        )

        # Initialize env with geo_weight = 0.5
        env_with_geo = SerrexCudaVecEnv(
            num_envs=2,
            bin_path="",
            spec_data=spec,
            device=device,
            dim=d,
            max_steps=16,
            geo_weight=0.5,
        )

        # Set perturbed non-orthogonal state
        perturbed = torch.eye(d, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1)
        perturbed[:, 0, 0] = 2.0  # Dilation
        env_no_geo.mat_a.copy_(perturbed)
        env_with_geo.mat_a.copy_(perturbed)

        loss_no_geo, defect_no_geo = env_no_geo._compute_losses(return_defect=True)
        loss_with_geo, defect_with_geo = env_with_geo._compute_losses(return_defect=True)

        # Defect losses must be identical
        torch.testing.assert_close(defect_no_geo, defect_with_geo)

        # Geodesic augmented loss must be strictly greater
        self.assertTrue((loss_with_geo > loss_no_geo).all())

        # Exact polar proxy calculation check:
        # M^T M - I: M has 2.0 at (0,0), so (M^T M)[0,0] = 4.0. diff = 3.0.
        # diff^2 = 9.0. proxy_sq = 0.25 * 9.0 = 2.25.
        # total_loss = defect + 0.5 * 2.25 = defect + 1.125.
        expected_diff = 0.5 * 2.25
        torch.testing.assert_close(
            loss_with_geo - defect_with_geo, torch.tensor([expected_diff, expected_diff])
        )


if __name__ == "__main__":
    unittest.main()
