# Serrex

Serrex is a GPU-accelerated solver for word problems on matrix groups and transformation monoids. You define a target matrix, an algebraic loss function, and a finite set of generator matrices. Serrex runs a parallel beam search on the Cayley graph of the generators to find a matrix product that reaches the target. When the search finds a path, Serrex verifies the product with double-precision arithmetic and saves a certificate file.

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

## Compile a specification

To compile a JSON specification into a binary descriptor and a static C struct without running the search, run `serrex compile`:

```bash
uv run serrex compile problems/putnam_1986_b6.json --out build/problems/putnam_1986_b6.bin --export-c build/gen/putnam_1986_b6.c
```

The compiler produces two files:
- A binary file of 18,496 bytes that matches the `ProblemDescriptor` struct layout.
- A C source file containing the static struct definition for embedded testing.

## Run benchmarks

To measure expansion throughput on your GPU, run `serrex bench`:

```bash
uv run serrex bench --dim 8 --generators 38 --beam-width 131072 --steps 50
```

The benchmark reports throughput in millions of states per second.

## Test and lint the code

To run the unit test suite, run `make test`:

```bash
make test
```

The suite runs 48 tests. To regenerate and verify this count, run the following command:

```bash
uv run python -m unittest discover -s tests -p 'test_*.py'
```

To run C and Python linters, run `make lint`:

```bash
make lint
```

The command runs `ruff` on Python source files and `clang` on C headers with the `-Werror` flag.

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

## Binary descriptor ABI

The C runtime uses a fixed-size struct named `ProblemDescriptor`, declared in `src/serrex.h`. The struct size is exactly 18,496 bytes, aligned to 64 bytes.

The struct layout contains the following fields:

- `problem_id`: An unsigned 32-bit integer identifier.
- `active_dim`: An unsigned 8-bit integer matrix dimension $d \le 16$.
- `transform_type`: An unsigned 8-bit integer transform code.
- `loss_mode`: An unsigned 8-bit integer loss code.
- `max_steps`: An unsigned 8-bit integer horizon limit.
- `num_opcodes`: An unsigned 8-bit integer count of active generators.
- `algebra_type`: An unsigned 8-bit integer set to 0 for groups or 1 for monoids.
- `inverse_table`: An array of 15 unsigned 8-bit integers mapping each generator index to its inverse index.
- `state_a`: An array of 256 32-bit floating-point numbers storing the initial matrix.
- `state_b`: An array of 256 32-bit floating-point numbers storing the auxiliary matrix.
- `target_mask`: An array of 256 32-bit floating-point numbers storing the target matrix.
- `generators`: A two-dimensional array of 15 by 256 32-bit floating-point numbers storing generator matrices.

## Directory structure

```
serrex/
├── AGENTS.md				# Operational rules for automated tools
├── Makefile				# Build and test recipes
├── problems/				# 72 canonical problem specifications in JSON
├── pyproject.toml			# Python package metadata and tool settings
├── src/					# C and Python source code
│	├── serrex/				# Python package
│	│	├── cayley_search.py # GPU beam search runner
│	│	├── cli.py			# Command-line entry points
│	│	├── compiler.py		# JSON problem compiler
│	│	├── preflight.py	# Geodesic bound analyzer
│	│	├── rewriter.py		# Word simplification rules
│	│	├── solver.py		# One-shot solver coordinator
│	│	└── verifier.py		# Double-precision certificate verifier
│	├── serrex_cuda_swarm.cu # CUDA kernel implementation
│	├── serrex_cuda_swarm.h	# CUDA host interface
│	└── serrex.h			# C ABI struct definition
├── tests/					# 48 unit tests
└── utils/					# Continuous optimization utilities
	├── continuous.py		# Variety optimization on Lie algebras
	└── quotient.py			# Quotient boundary certifier
```
