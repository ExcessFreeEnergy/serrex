---
name: noyer-problem-compiler
description: Translates mathematical problems into Noyer C data objects and binary ProblemDescriptors for RL-based Lie group untangling and certificate discovery.
---

# Noyer Problem Compiler & Mathematical Translation Skill

This skill guides an AI assistant or human researcher in translating natural language mathematical propositions, algebraic structures, and geometric invariants into ingestible Noyer C data objects and binary `ProblemDescriptor` files (`.bin`).

---

## 1. Operational Paradigm: "RL as an Instance Solver"

Noyer operates on the **Instance Solver Paradigm** (analogous to DeepMind's AlphaTensor and AlphaDev):
1. A specific mathematical problem is compiled into an 18,496-byte 64-byte aligned binary descriptor (`problem.bin`).
2. Noyer spins up vectorized PufferLib environments (4,096+ parallel instances).
3. PPO trains from scratch against that specific problem instance for 20M–50M steps (~30–60 seconds at 30M–60M SPS).
4. The **mathematical proof** is the sequence of discovered discrete Lie group generators (the word trajectory) that drives the loss to machine zero ($< 10^{-4}$).

The agent's observation vector contains dynamic state matrices ($A_t, B_t$ or $S_t$) and runtime telemetry. The generator matrices $G_0 \dots G_{14}$ are fixed algebraic operators in the environment.

---

## 2. Invariant Rules & Mathematical Constraints

Every problem submitted to Noyer must strictly adhere to these fundamental constraints:

1. **Invertible Group Actions Only ($GL(d, \mathbb{R})$, $SL(d, \mathbb{R})$, $Sp(2n, \mathbb{R})$)**:
   - All 15 action generators $G_0 \dots G_{14}$ must be strictly invertible ($\det(G_i) \neq 0$).
   - Every generator $G_i$ must have an exact inverse $G_{\text{inv}[i]}$ present in the action set:
     $$G_i \cdot G_{\text{inv}[i]} = I_d \quad (\text{error } < 10^{-6})$$
   - **No Singular Projections**: Noyer is a continuous Lie group untangling engine. An invertible matrix cannot annihilate a non-zero matrix ($Y M \neq \mathbf{0}$). Do not formulate problems requiring singular projections ($P^2 = P, \det = 0$).

2. **AVX2 SIMD Dimension Constraints ($d \in \{8, 16\}$)**:
   - Noyer's C kernel uses 8-wide AVX2 registers (`_mm256_*`).
   - Sizing is strictly $d = 8$ or $d = 16$.
   - Any sub-8 structure (e.g. $d = 4$) must be embedded in the upper-left block of an $8 \times 8$ matrix with lower-right identity padding $I_{8-d}$:
     $$M_{8 \times 8} = \begin{pmatrix} M_{4 \times 4} & 0 \\ 0 & I_4 \end{pmatrix}$$

3. **Untangling Dynamics (No Trivial Step-0 Wins)**:
   - The initial canonical matrices $(A_0, B_0)$ must be scrambled under a non-abelian similarity word:
     $$A_{\text{init}} = U A_0 U^{-1}, \quad B_{\text{init}} = U B_0 U^{-1} \quad (U = \prod G_{w_i})$$
   - Step-0 loss must be strictly positive ($\text{Loss}(0) > 0$). The environment must never award a win before the agent takes an action.

---

## 3. The 4 Certified Problem Archetypes

| Archetype | Mathematical Domain | State Representation | Action Transformation | Loss Mode | Target Goal / Certificate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Lie Solvability / Borel Triangulation** | Solvable Lie algebras, Jacobson's Lemma, Lie's Theorem, nilpotency (Putnam 1969) | Scrambled pair $(A, B) \in \mathbb{R}^{d \times d} \times \mathbb{R}^{d \times d}$ | Conjugacy: $(P A P^{-1}, P B P^{-1})$ with $P \in SL(d)$ | `LOSS_LIE_SOLVABILITY` (0) | $\|\operatorname{lower\_tri}(A)\|_F^2 + \|\operatorname{lower\_tri}(B)\|_F^2 = 0$ (simultaneous triangulation) |
| **2. Symplectic Invariant Recovery** | Coupled Hamiltonians, oscillator decoupling, symplectomorphisms | Frame $S \in \mathbb{R}^{2n \times 2n}$ | Left-multiplication: $S \leftarrow G S$ with $G \in Sp(2n)$ | `LOSS_SYMPLECTIC_IDENTITY` (1) | $\|S^T \Omega S - \Omega\|_F^2 + \|\operatorname{off\_diag}(S)\|_F^2 = 0$ |
| **3. Word Problem / Cayley Geodesic** | Knot invariants, braid reductions, discrete group presentations | Word state $W \in \mathbb{R}^{d \times d}$ | Left-multiplication: $W \leftarrow G_a W$ ($G_a \in \text{ISA}$) | `LOSS_SYMPLECTIC_IDENTITY` (1) | $\|W - I_d\|_F^2 = 0$ (geodesic reduction to identity) |
| **4. Simultaneous Spectral Diagonalization** | Commuting observables $[A, B] = 0$, cyclic rings $\mathbb{Z}/N\mathbb{Z}$ (Fourier characters) | Pair $(A, B)$ or operator $A$ | Conjugacy: $P A P^{-1}, P B P^{-1}$ with $P \in SL(d)$ | `LOSS_SPECTRAL_DIAGONAL` (3) | $\|\operatorname{off\_diag}(A)\|_F^2 + \|\operatorname{off\_diag}(B)\|_F^2 = 0$ (joint eigenbasis discovery) |

---

## 4. Problem Descriptor ABI & Memory Specification

The binary `.bin` file has a fixed size of **18,496 bytes** ($289 \times 64$ bytes, 64-byte cacheline aligned):

```c
typedef struct __attribute__((aligned(64))) {
    // Header (16 bytes)
    uint32_t problem_id;       // Unique problem identifier
    uint8_t active_dim;        // Active dimension d (8 or 16)
    uint8_t transform_type;    // 0: TRANSFORM_CONJUGACY_PAIR, 1: TRANSFORM_LEFT_MULT
    uint8_t loss_mode;         // 0: LIE_SOLVABILITY, 1: SYMPLECTIC, 2: INVARIANT_SUBSPACE, 3: SPECTRAL_DIAGONAL
    uint8_t max_steps;         // Episode horizon (default 64)
    uint8_t num_opcodes;       // 15
    uint8_t benchmark_id;      // Benchmark class
    uint8_t is_instance;       // 1: Fixed instance search (exact S_0), 0: ADR benchmark curriculum
    uint8_t reserved[5];       // Zero-padded

    // Invertible ISA inverse table (16 bytes: 15 opcodes + 1 pad)
    uint8_t inverse_table[15];
    uint8_t pad0;

    // Canonical / target state matrices (1024 bytes each, 256 floats)
    float state_a[256];        // Canonical ground-state matrix A_0
    float state_b[256];        // Canonical ground-state matrix B_0
    float target_mask[256];    // Projection mask or invariant form Omega

    // Action generators (15 * 256 * 4 = 15,360 bytes)
    float generators[15][256]; // G_0 ... G_14

    // Normalization & cacheline pad (32 bytes)
    float base_norm;           // Ground-state Frobenius norm for loss normalization
    uint8_t pad1[28];          // Pad to 18,496 bytes
} ProblemDescriptor;
```

---

## 5. JSON Specification Schema

LLMs should emit problem specifications adhering to this JSON schema:

```json
{
  "problem_id": 101,
  "name": "jacobson_solvability_dim8",
  "active_dim": 8,
  "transform_type": "TRANSFORM_CONJUGACY_PAIR",
  "loss_mode": "LOSS_LIE_SOLVABILITY",
  "max_steps": 64,
  "is_instance": 1,
  "inverse_table": [0, 3, 4, 1, 2, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13],
  "canonical_a": [
    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "..."
  ],
  "canonical_b": [
    [7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "..."
  ],
  "target_mask": [
    "..."
  ],
  "generators": [
    [ /* G_0: Identity (8x8) */ ],
    [ /* G_1: Transvection 0->1 */ ],
    "..."
  ]
}
```

> [!NOTE]
> Set `"is_instance": 1` when formulating a concrete mathematical instance to be untangled directly from its initial state ($S_0$). When `"is_instance": 0`, Noyer applies random ADR curriculum scrambles for benchmark training.

---

## 6. Worked Examples

### Example A: Jacobson's Lemma / Borel Triangulation ($d = 8$)

**Statement**: Prove that the commutator $C = [A, B]$ is nilpotent when $[A, [A, B]] = 0$.
**Formulation**:
- Archetype 1 (`TRANSFORM_CONJUGACY_PAIR`, `LOSS_LIE_SOLVABILITY`).
- $A_0$ is standard nilpotent upper shift block ($A_{i, i+1} = 1$).
- $B_0$ is diagonal grading matrix $\operatorname{diag}(7, 6, \dots, 0)$.
- Both are scrambled with a non-abelian word $U$.
- The RL agent untangles $P A P^{-1}$ and $P B P^{-1}$ until lower-triangular norms vanish.
- Triangulation proves simultaneous solvability; hence $[A, B]$ has strictly zero diagonal and is nilpotent.

### Example B: Cyclic Group $C_4$ Character Diagonalization ($d = 8$)

**Statement**: Prove that the cyclic translation $x \mapsto x + 1 \pmod 4$ decomposes into 4 orthogonal Fourier characters.
**Formulation**:
- Archetype 4 (`TRANSFORM_CONJUGACY_PAIR`, `LOSS_SPECTRAL_DIAGONAL`).
- $C \in SO(4)$ is the cyclic permutation matrix, embedded in the upper $4 \times 4$ block of $d = 8$ with $I_4$ padding.
- Scramble $A_{\text{init}} = U A_0 U^{-1}$.
- The RL agent applies $SL(8)$ generators to minimize off-diagonal energy $\|\operatorname{off\_diag}(P A_{\text{init}} P^{-1})\|_F^2$.
- The discovered basis $P^*$ is the Discrete Fourier Transform matrix of $C_4$, placing eigenvalues $\{1, i, -1, -i\}$ on the diagonal.

---

## 7. Unified Solving Pipeline & CLI Workflow

Noyer provides a **unified single-command solving pipeline** that ingests any JSON problem specification, compiles `.bin` and `.c` artifacts into the git-ignored `build/problems/` directory, executes vectorized PPO simulation with the authentic PufferLib Rich TUI dashboard, captures the winning certificate word, verifies the certificate in double precision (`np.float64`) down to machine precision ($< 10^{-10}$ defect), and exports the certificate report:

```bash
# 1. One-shot solve any problem specification:
uv run noyer solve problems/putnam_1986_b6.json

# 2. Custom configuration options:
uv run noyer solve problems/putnam_1986_b6.json \
    --envs 1024 \
    --threads 16 \
    --timesteps 5000000 \
    --out build/problems/putnam_1986_b6_certificate.json

# 3. Standalone compilation to build/problems/ (no RL):
uv run noyer compile problems/putnam_1986_b6.json
```

> [!IMPORTANT]
> **Build Hygiene Rule**: Binary descriptor files (`*.bin`) must **never** be committed to git. All generated artifacts (`.bin`, `.c`, and `_certificate.json`) are dumped exclusively into `build/problems/`.
