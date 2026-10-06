# Serrex Problem Compiler & Mathematical Translation Skill

This document is the root-level reference for translating mathematical problems into Serrex C data objects, reversible semantic dictionaries, and binary `ProblemDescriptor` files (`.bin`).

See full skill package with mathematical foundations (Gröbner–Shirshov bases & Knuth–Bendix completion), representation theory cookbook, 7-slot generator synthesis algorithm, and 7-step translation protocol in [.agents/skills/serrex-problem-compiler/SKILL.md](file://___ROOT_SERREX_PATH___/.agents/skills/serrex-problem-compiler/SKILL.md).

---

## 1. Operational Paradigm: GPU Swarm Search on Cayley Graphs

Serrex operates on the **Instance Solver Paradigm** (analogous to DeepMind's AlphaTensor and AlphaDev):
1. A specific mathematical problem is compiled into an 18,496-byte 64-byte aligned binary descriptor (`problem.bin`) alongside a reversible JSON specification (`problem.json`).
2. Serrex executes hyper-optimized **CUDA Swarm Search / Wide Beam GEMM Expansion** exploring the Cayley graph $\Gamma(G, S)$ or Lie variety $\mathcal{V} \subset GL(d, \mathbb{R})$ at $>290\text{M}$ states per second on GPU.
3. The **mathematical proof certificate** is the discovered sequence of discrete Lie group generators (the word trajectory $W^* = G_{a_k} \cdots G_{a_1}$) that drives the defect functional to machine zero ($< 10^{-6}$).
4. The double-precision verifier replays $W^*$ down to $< 10^{-10}$ defect and consumes the `semantic_dictionary` to decompile the trajectory into a human-readable proof certificate.

---

## 2. Mathematical Feasibility & Suitability Gate (Negative Classification)

> [!IMPORTANT]
> **GATE CHECK REQUIRED BEFORE COMPILATION**
> An LLM or compiler MUST evaluate every candidate mathematical proposition against the following 5 rejection criteria before generating any Serrex data structures:
> 1. **Universal Induction over Arbitrary Parameter $n$ ($\forall n \in \mathbb{N}$)**: Reject unless restricted to a concrete finite dimension instance ($n \le 8$ or $n \le 16$).
> 2. **Non-Linear Group Presentations & Undecidable Word Problems**: Reject groups lacking faithful linear representations in dimension $d \le 16$ (e.g., Higman group, infinite Burnside groups, Boone groups).
> 3. **Modular, Finite-Field ($\mathbb{F}_p$), and $p$-Adic Field Arithmetic**: Reject problems based on discrete modular arithmetic or non-archimedean fields without continuous Lie gradients.
> 4. **Infinite-Dimensional Non-Jet Systems**: Reject general Banach/Hilbert space PDE problems unless localized to a finite-order Taylor jet space $\mathcal{J}^k$.
> 5. **Non-Invertible / Singular Projective Actions**: Reject formulations requiring singular projections ($\det = 0$); all actions must be invertible Lie group generators.

---

## 3. The 4 Certified Problem Archetypes

| Archetype | Mathematical Domain | State Representation | Action Transformation | Loss Mode | Target Goal / Certificate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Lie Solvability / Borel Triangulation** | Solvable Lie algebras, Jacobson's Lemma, Lie's Theorem, nilpotency | Scrambled pair $(A, B) \in \mathbb{R}^{d \times d} \times \mathbb{R}^{d \times d}$ | Conjugacy: $(P A P^{-1}, P B P^{-1})$ with $P \in SL(d)$ | `LOSS_LIE_SOLVABILITY` (0) | $\|\operatorname{lower\_tri}(A)\|_F^2 + \|\operatorname{lower\_tri}(B)\|_F^2 = 0$ (simultaneous triangulation) |
| **2. Symplectic Invariant Recovery** | Coupled Hamiltonians, oscillator decoupling, symplectomorphisms | Frame $S \in \mathbb{R}^{2n \times 2n}$ | Left-multiplication: $S \leftarrow G S$ with $G \in Sp(2n)$ | `LOSS_SYMPLECTIC_IDENTITY` (1) | $\|S^T \Omega S - \Omega\|_F^2 + \|\operatorname{off\_diag}(S)\|_F^2 = 0$ |
| **3. Word Problem / Cayley Geodesic** | Knot invariants, braid reductions, discrete group presentations | Word state $W \in \mathbb{R}^{d \times d}$ | Left-multiplication: $W \leftarrow G_a W$ ($G_a \in \text{ISA}$) | `LOSS_SYMPLECTIC_IDENTITY` (1) with $J = I_d$ | $\|W - I_d\|_F^2 = 0$ (geodesic reduction to identity) |
| **4. Simultaneous Spectral Diagonalization** | Commuting observables $[A, B] = 0$, Jet spaces $\mathcal{J}^k(M)$, Fourier characters | Pair $(A, B)$ or operator $A$ | Conjugacy: $P A P^{-1}, P B P^{-1}$ with $P \in SL(d)$ | `LOSS_SPECTRAL_DIAGONAL` (3) | $\|\operatorname{off\_diag}(A)\|_F^2 + \|\operatorname{off\_diag}(B)\|_F^2 = 0$ (joint eigenbasis discovery) |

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
    float generators[15][256]; // G_0 ... G_14 (15,360 bytes)

    // Normalization & cacheline pad (32 bytes)
    float base_norm;           // Ground-state Frobenius norm for loss normalization
    uint8_t pad1[28];          // Pad to 18,496 bytes
} ProblemDescriptor;
```

---

## 5. Unified Solving Pipeline & CLI Workflow

```bash
# 1. One-shot solve & verify:
uv run serrex solve problems/<problem_name>.json

# 2. Standalone compilation to build/problems/*.bin:
uv run serrex compile problems/<problem_name>.json
```
