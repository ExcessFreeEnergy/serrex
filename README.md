# Serrex

Serrex is a CUDA graph search engine that solves bounded reachability, finds minimal words, and compresses geodesic paths across discrete endomorphisms, Lie group varieties, and non-commutative monoids. Serrex maps rewrite rules and generator sets to deterministic transition operators on discrete coordinate vectors ($\mathbf{s} \in \{0, \dots, d-1\}^d$ for $d \le 256$) or dense real matrix rings ($M_d(\mathbb{R})$ for $2 \le d \le 64$, up to 64 generators). A variance-controlled beam search explores the resulting Cayley digraph directly on the GPU using warp-cooperative register pipelines ($d \in \{8, 16\}$ and discrete vectors) and batched cuBLAS ($d \le 64$) with lagged asynchronous host synchronization and device-side early termination.

## Solve a problem

To solve a problem specification, pass the JSON file to `serrex solve`:

```bash
uv run serrex solve problems/putnam_1986_b6.json
```

The command compiles the specification, runs the GPU search, verifies the discovered word in double precision (`float64`), and writes a certificate to `build/certs/<name>_certificate.json` (for `problems/putnam_1986_b6.json`, `build/certs/putnam_1986_b6_symplectic_identity_dim8_certificate.json`).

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

To compile a JSON specification into a binary descriptor and a static C struct without running the search (supported for $d \le 16$), run `serrex compile`:

```bash
uv run serrex compile problems/putnam_1986_b6.json --out build/problems/putnam_1986_b6.bin --export-c build/gen/putnam_1986_b6.c
```

## Problem specification format

- `name`: A string identifier for the problem.
- `active_dim`: An integer $d$ setting the state dimension ($2 \le d \le 64$ for matrices; $2 \le d \le 256$ for discrete vectors; `.bin`/`.c` exports serialize $d \le 16$).
- `algebra_type`: A string set to `ALGEBRA_GROUP` for invertible systems, or `ALGEBRA_MONOID` for non-invertible systems.
- `transform_type`: A string set to `TRANSFORM_LEFT_MULT` for left multiplication, `TRANSFORM_CONJUGACY_PAIR` for similarity orbits $(G A G^{-1}, G B G^{-1})$, or `TRANSFORM_DISCRETE_VECTOR` for discrete vector composition.
- `loss_mode`: A string selecting the objective metric: `LOSS_LIE_SOLVABILITY`, `LOSS_SYMPLECTIC_IDENTITY`, `LOSS_INVARIANT_SUBSPACE`, `LOSS_SPECTRAL_DIAGONAL`, `LOSS_TARGET_MATRIX`, `LOSS_SUBSPACE_CONTAINMENT`, `LOSS_PAIRWISE_SYNCHRONIZING`, `LOSS_IMAGE_DEFECT`, or `LOSS_DISCRETE_HAMMING`.
- `max_steps`: An integer search horizon.
- `canonical_a` (and optional `canonical_b`): $d \times d$ initial state matrices (or `canonical_vector` of length $d$ for `TRANSFORM_DISCRETE_VECTOR`).
- `target_mask`: $d \times d$ target or projector matrix (or `target_vector` of length $d$ for `TRANSFORM_DISCRETE_VECTOR`).
- `generators`: List of $d \times d$ generator matrices, up to 64 generators (or `generator_vectors` for `TRANSFORM_DISCRETE_VECTOR`).
- `inverse_table`: List of involutive inverse generator indices (`255` for non-invertible generators under `ALGEBRA_MONOID`).
- `semantic_dictionary`: Metadata describing the theorem statement, generator meanings (`G_0`, ...), and proof-decompilation template.

## References

- [First return, then explore](https://doi.org/10.1038/s41586-020-03157-9)
- [Go-Explore: a New Approach for Hard-Exploration Problems](https://arxiv.org/abs/1901.10995)
