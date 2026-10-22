# Serrex

Serrex is a CUDA graph search engine that solves bounded reachability, finds minimal words, and compresses geodesic paths across discrete endomorphisms and non-commutative monoids. Serrex maps rewrite rules and generator sets to deterministic transition operators on packed 64-element coordinate vectors ($\mathbf{s} \in [0, d-1]^d$ for $d \le 64$) or dense matrix rings ($M_d(\mathbb{R})$, $M_d(\mathbb{F}_p)$). A variance-controlled beam search explores the resulting Cayley digraph directly on the GPU. Warp-synchronous register pipelines evaluate every transition step without CPU round-trips or host synchronization.

## Solve a problem

To solve a problem specification, pass the JSON file to `serrex solve`:

```bash
uv run serrex solve problems/putnam_1986_b6.json
```

The command compiles the specification, runs the GPU search, and writes a certificate to `build/certs/putnam_1986_b6_certificate.json`.

To read a JSON specification from standard input and emit machine-readable JSON to standard output, pass the `--stdin` and `--json` flags:

```bash
uv run serrex solve --stdin --json < problems/putnam_1986_b6.json
```

To limit the search depth, pass the `--max-depth` flag:

```bash
uv run serrex solve problems/putnam_1986_b6.json --max-depth 64
```

To adjust the number of frontier states kept at each depth level, pass the `--beam-width` flag:

```bash
uv run serrex solve problems/putnam_1986_b6.json --beam-width 65536
```
To compile a JSON specification into a binary descriptor and a static C struct without running the search, run `serrex compile`:

```bash
uv run serrex compile problems/putnam_1986_b6.json --out build/problems/putnam_1986_b6.bin --export-c build/gen/putnam_1986_b6.c
```

## Problem specification format

Problem specifications are stored as JSON files in `problems/`. The repository contains 72 problem files. To regenerate and verify this count, run the following command:

```bash
ls problems/*.json | wc -l
```

Each JSON file defines the following fields:

- `name`: A string identifier for the problem.
- `active_dim`: An integer from 1 to 16 that sets the matrix dimension $d$.
- `algebra_type`: A string set to `ALGEBRA_GROUP` for invertible systems, or `ALGEBRA_MONOID` for non-invertible systems.
- `transform_type`: A string set to `TRANSFORM_LEFT_MULT` for direct multiplication, `TRANSFORM_CONJUGACY_PAIR` for similarity orbits, or `TRANSFORM_DISCRETE_VECTOR` for transition vectors.
- `loss_mode`: A string that selects the objective metric, such as `LOSS_TARGET_MATRIX`, `LOSS_SYMPLECTIC_IDENTITY`, `LOSS_LIE_SOLVABILITY`, or `LOSS_DISCRETE_HAMMING`.
- `max_steps`: An integer search horizon.
- `state_a`: A list of $d \times d$ numbers in row-major order for the initial state.
- `target_matrix`: A list of $d \times d$ numbers for the goal state.
- `generator_matrices`: A list of generator matrices, where each matrix contains $d \times d$ numbers.

## References

- [1000 Layer Networks for Self-Supervised RL: Scaling Depth Can Enable New Goal-Reaching Capabilities](https://arxiv.org/abs/2503.14858)
- [Contrastive Learning as Goal-Conditioned Reinforcement Learning](https://arxiv.org/abs/2206.07568)
- [First return, then explore](https://doi.org/10.1038/s41586-020-03157-9)
- [Go-Explore: a New Approach for Hard-Exploration Problems](https://arxiv.org/abs/1901.10995)
- [Scaffolding to Superhuman: How Curriculum Learning Solved 2048 and Tetris](https://kywch.github.io/blog/2025/12/curriculum-learning-2048-tetris/)
