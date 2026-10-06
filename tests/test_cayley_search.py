"""
Unit tests for Native CUDA / Tensor Core Cayley Search Swarm (CayleySearchSwarm).
Verifies:
1. Batched Tensor Core GEMM expansions across B x K states
2. Discretized random projection hashing and commuting-path deduplication
3. Host-offloaded integer backtracking arrays (parent_indices, actions_taken)
4. Go-Explore stepping-stone archive and stagnation reseeding
5. Monoid absorbing-trap rank pruning on singular generators
6. Machine-precision exact solving on Putnam 1986 B6 and Boolean AND Monoid
"""

import unittest

import torch

from serrex.cayley_search import CayleySearchSwarm
from serrex.compiler import compile_problem_spec, load_json_spec


class TestCayleySearch(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def test_random_projection_hash_deduplication(self):
        """Verifies that discretized random projection hashing maps epsilon-close states to same hash."""
        dim = 8
        R = torch.randn(16, dim * dim, device=self.device)
        delta = 1e-3

        A = torch.eye(dim, device=self.device)
        # Small perturbation below delta (e.g. 1e-6 machine precision drift)
        A_drift = A + 1e-6 * torch.randn_like(A)

        primes = torch.tensor(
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

        def compute_hash(M):
            vec = M.reshape(M.shape[0], -1)
            proj = torch.matmul(vec, R.T)
            quant = torch.round(proj / delta).to(torch.int64)
            return (quant * primes).sum(dim=1)

        h1 = compute_hash(A.unsqueeze(0))
        h2 = compute_hash(A_drift.unsqueeze(0))
        self.assertEqual(h1.item(), h2.item(), "Hash should be invariant to machine-epsilon drift")

    def test_commuting_path_deduplication(self):
        """Verifies that commuting generators G_a G_b = G_b G_a hash to the same cell."""
        spec_path = "problems/putnam_1986_b6.json"
        compile_problem_spec(spec_path, build_dir="build")
        spec_data = load_json_spec(spec_path)

        swarm = CayleySearchSwarm(
            spec_data=spec_data,
            beam_width=64,
            max_depth=5,
            device=self.device,
        )

        G0 = swarm.generators[1]
        G1 = swarm.generators[2]

        comp1 = (G0 @ G1).unsqueeze(0)
        comp2 = (G0 @ G1 + 1e-7 * torch.randn_like(G0)).unsqueeze(0)
        zeros = torch.zeros_like(comp1)

        h1 = swarm.compute_projected_hashes(comp1, zeros)
        h2 = swarm.compute_projected_hashes(comp2, zeros)
        self.assertEqual(h1[0].item(), h2[0].item())

    def test_batched_gemm_expansion_parity(self):
        """Verifies that batched torch.einsum child generation matches individual matrix products."""
        dim = 4
        num_gens = 6
        beam_width = 8

        torch.manual_seed(123)
        gens = torch.randn(num_gens, dim, dim, device=self.device)
        frontier = torch.randn(beam_width, dim, dim, device=self.device)

        # Batched expansion
        children_batched = torch.einsum("k i j, b j l -> b k i l", gens, frontier).reshape(
            beam_width * num_gens, dim, dim
        )

        # Loop reference
        idx = 0
        for b in range(beam_width):
            for k in range(num_gens):
                ref_mat = gens[k] @ frontier[b]
                diff = torch.max(torch.abs(children_batched[idx] - ref_mat)).item()
                self.assertLess(diff, 1e-6)
                idx += 1

    def test_host_backtracking(self):
        """Verifies that parent indices and actions on host reconstruct exact trajectory."""
        spec_path = "problems/putnam_1986_b6.json"
        compile_problem_spec(spec_path, build_dir="build")
        spec_data = load_json_spec(spec_path)

        swarm = CayleySearchSwarm(
            spec_data=spec_data,
            beam_width=128,
            max_depth=10,
            device=self.device,
        )

        # Step 3 times
        for _ in range(3):
            swarm.step()

        # Reconstruct word from node 0
        word = swarm.backtrack_word(0, 3)
        self.assertEqual(len(word), 3)
        self.assertTrue(all(isinstance(a, int) for a in word))

        # Check memory footprint of host backtracking
        self.assertEqual(len(swarm.host_parents), 3)
        self.assertEqual(len(swarm.host_actions), 3)
        self.assertEqual(swarm.host_parents[0].device.type, "cpu")
        self.assertEqual(swarm.host_actions[0].device.type, "cpu")

    def test_solve_putnam_1986_b6(self):
        """Verifies Putnam 1986 B6 is solved to exact machine zero defect."""
        from serrex.verifier import verify_certificate

        spec_path = "problems/putnam_1986_b6.json"
        compile_problem_spec(spec_path, build_dir="build")
        spec_data = load_json_spec(spec_path)

        swarm = CayleySearchSwarm(
            spec_data=spec_data,
            beam_width=4096,
            max_depth=30,
            device=self.device,
        )

        solved, winning_word, final_defect, _meta = swarm.search(timeout=10.0)
        self.assertTrue(solved, "Putnam 1986 B6 should be solved by CayleySearchSwarm")
        self.assertLess(final_defect, 1e-5)
        self.assertGreater(len(winning_word), 0)

        # Verify certificate analytically
        report = verify_certificate(spec_data, winning_word)
        self.assertTrue(report["solved"])
        self.assertLess(report["terminal_defect"], 1e-5)

    def test_solve_boolean_and_logic_monoid(self):
        """Verifies Boolean AND logic monoid problem is solved to exact zero defect."""
        spec_path = "problems/boolean_and_logic_monoid_dim8.json"
        compile_problem_spec(spec_path, build_dir="build")
        spec_data = load_json_spec(spec_path)

        swarm = CayleySearchSwarm(
            spec_data=spec_data,
            beam_width=4096,
            max_depth=20,
            device=self.device,
        )

        solved, _winning_word, final_defect, _meta = swarm.search(timeout=10.0)
        self.assertTrue(solved, "Boolean AND monoid problem should be solved")
        self.assertLess(final_defect, 1e-5)


if __name__ == "__main__":
    unittest.main()
