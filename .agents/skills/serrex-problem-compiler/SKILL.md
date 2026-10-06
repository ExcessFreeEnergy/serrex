---
name: serrex-problem-compiler
description: Translates mathematical problems (algebraic, geometric, and infinite-dimensional functional/analysis statements) into Serrex C data objects, reversible semantic dictionaries, and binary ProblemDescriptors for RL-based Lie group untangling and certificate discovery.
---

# Serrex Problem Compiler & Mathematical Translation Skill

This skill guides an AI assistant or human researcher in translating natural language mathematical propositions, algebraic structures, geometric invariants, and infinite-dimensional analysis problems into ingestible Serrex C data objects, reversible semantic dictionaries, and binary `ProblemDescriptor` files (`.bin`).

---

## 1. Operational Paradigm: "RL as an Instance Solver"

Serrex operates on the **Instance Solver Paradigm** (analogous to DeepMind's AlphaTensor and AlphaDev):
1. A specific mathematical problem is compiled into an 18,496-byte 64-byte aligned binary descriptor (`build/problems/problem.bin`) alongside a reversible JSON specification (`problem.json`).
2. Serrex spins up vectorized PufferLib environments (1,024–4,096 parallel instances) backed by AVX2 SIMD and OpenMP.
3. PPO + Go-Explore stepping-stone archiving trains against that specific problem instance for 20M–50M steps (~30–60 seconds at high SPS).
4. The **mathematical proof** is the sequence of discovered discrete Lie group generators (the word trajectory $W^* = G_{a_k} \dots G_{a_1}$) that drives the Lie defect to machine zero ($< 10^{-6}$).
5. The **verifier** consumes $W^*$ and the problem's `semantic_dictionary` to decompile the matrix trajectory back into a human-readable, step-by-step mathematical proof.

---

## 2. Invariant Rules & Mathematical Constraints

Every problem submitted to Serrex must strictly adhere to these fundamental constraints:

1. **Invertible Group Actions Only ($GL(d, \mathbb{R})$, $SL(d, \mathbb{R})$, $Sp(2n, \mathbb{R})$)**:
   - All 15 action generators $G_0 \dots G_{14}$ must be strictly invertible ($\det(G_i) \neq 0$).
   - Every generator $G_i$ must have an exact inverse $G_{\text{inv}[i]}$ present in the action set:
     $$G_i \cdot G_{\text{inv}[i]} = I_d \quad (\text{error } < 10^{-6})$$
   - **No Singular Projections**: Serrex is a continuous Lie group untangling engine. An invertible matrix cannot annihilate a non-zero matrix ($Y M \neq \mathbf{0}$). Do not formulate problems requiring singular projections ($P^2 = P, \det = 0$).

2. **AVX2 SIMD Dimension Constraints ($d \in \{8, 16\}$)**:
   - Serrex's C kernel uses 8-wide AVX2 registers (`_mm256_*`).
   - Sizing is strictly $d = 8$ or $d = 16$.
   - Any sub-8 structure (e.g. $d = 4$) must be embedded in the upper-left block of an $8 \times 8$ matrix with lower-right identity padding $I_{8-d}$:
     $$M_{8 \times 8} = \begin{pmatrix} M_{4 \times 4} & 0 \\ 0 & I_4 \end{pmatrix}$$

3. **Untangling Dynamics (No Trivial Step-0 Wins)**:
   - The initial canonical matrices $(A_0, B_0)$ must be scrambled under a non-abelian similarity word:
     $$A_{\text{init}} = U A_0 U^{-1}, \quad B_{\text{init}} = U B_0 U^{-1} \quad (U = \prod G_{w_i})$$
   - Step-0 loss must be strictly positive ($\text{Loss}(0) > 0$). The environment must never award a win before the agent takes an action.

4. **Reversible Semantic Grounding**:
   - Every problem MUST include a `semantic_dictionary` mapping state coordinates, actions, and target invariants back into natural mathematical definitions so that discovered trajectories decompile into rigorous human-readable proofs.

5. **Plain-Text Problem Statement Header**:
   - Every JSON problem specification MUST begin with a top-of-file comment (`// Problem Statement: ...`) stating the original mathematical proposition, theorem, or invariant in clear natural language.
   - Serrex's problem compiler and verifier automatically strip and support C-style comments (`//` and `/* */`) in problem JSON files, preserving the comment for human readability, auditability, and verification.

---

## 3. The 4 Certified Problem Archetypes & Jet Space Embedding

| Archetype | Mathematical Domain | State Representation | Action Transformation | Loss Mode | Target Goal / Certificate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Lie Solvability / Borel Triangulation** | Solvable Lie algebras, Jacobson's Lemma, Lie's Theorem, nilpotency | Scrambled pair $(A, B) \in \mathbb{R}^{d \times d} \times \mathbb{R}^{d \times d}$ | Conjugacy: $(P A P^{-1}, P B P^{-1})$ with $P \in SL(d)$ | `LOSS_LIE_SOLVABILITY` (0) | $\|\operatorname{lower\_tri}(A)\|_F^2 + \|\operatorname{lower\_tri}(B)\|_F^2 = 0$ (simultaneous triangulation) |
| **2. Symplectic Invariant Recovery** | Coupled Hamiltonians, oscillator decoupling, symplectomorphisms | Frame $S \in \mathbb{R}^{2n \times 2n}$ | Left-multiplication: $S \leftarrow G S$ with $G \in Sp(2n)$ | `LOSS_SYMPLECTIC_IDENTITY` (1) | $\|S^T \Omega S - \Omega\|_F^2 + \|\operatorname{off\_diag}(S)\|_F^2 = 0$ |
| **3. Word Problem / Cayley Geodesic** | Knot invariants, braid reductions, discrete group presentations | Word state $W \in \mathbb{R}^{d \times d}$ | Left-multiplication: $W \leftarrow G_a W$ ($G_a \in \text{ISA}$) | `LOSS_SYMPLECTIC_IDENTITY` (1) | $\|W - I_d\|_F^2 = 0$ (geodesic reduction to identity) |
| **4. Simultaneous Spectral Diagonalization & Jet Space Invariants** | Commuting observables $[A, B] = 0$, Jet spaces $\mathcal{J}^k(M)$, Fourier characters, PDE invariants | Pair $(A, B)$ or operator $A$ | Conjugacy: $P A P^{-1}, P B P^{-1}$ with $P \in SL(d)$ | `LOSS_SPECTRAL_DIAGONAL` (3) | $\|\operatorname{off\_diag}(A)\|_F^2 + \|\operatorname{off\_diag}(B)\|_F^2 = 0$ (joint eigenbasis discovery / canonical jet frame) |

---

## 4. Representing Infinite Functions via Jet Spaces ($\mathcal{J}^k$)

A primary mathematical capability in Serrex is representing **infinite-dimensional functional analysis, differential equations, and smooth functions** on finite-dimensional Lie groups using the **$k$-th Order Jet Functor**:

$$\mathcal{J}^k : C^\infty(\mathbb{R}^n) \to \mathbb{R}[x_1, \dots, x_n] / \mathfrak{m}^{k+1}$$

### Mathematical Foundation:
1. **Truncated Polynomial Ring Representation**:
   Any smooth function $f(x_1, \dots, x_n)$ in the neighborhood of a point (e.g. $x_0 = 0$) is uniquely specified up to order $k$ by its Taylor jet:
   $$j^k f(0) = \sum_{|\alpha| \le k} \frac{1}{\alpha!} \frac{\partial^{|\alpha|} f}{\partial x^\alpha}(0) \, x^\alpha$$
   This forms a finite-dimensional vector space of dimension $D = \binom{n + k}{k}$.

2. **Canonical Jet Coordinates in $d = 8$ and $d = 16$**:
   - **For $n = 2$ variables, order $k = 2$**:
     The basis monomials are $\mathcal{B}_2 = \{1, x, y, x^2, xy, y^2\}$, dimension $D = 6$.
     Embedded into Serrex's $d = 8$ space with identity padding $I_2$:
     $$\mathbf{e} = (1, x, y, x^2, xy, y^2, 0, 0)^T$$
   - **For $n = 2$ variables, order $k = 3$**:
     $\mathcal{B}_3 = \{1, x, y, x^2, xy, y^2, x^3, x^2 y, x y^2, y^3\}$, dimension $D = 10$.
     Embedded into Serrex's $d = 16$ space with identity padding $I_6$.
   - **For $n = 3$ variables, order $k = 2$**:
     Dimension $D = \binom{3+2}{2} = 10$, embedded into $d = 16$.

3. **Coordinate Diffeomorphisms as Lie Group Actions**:
   Smooth coordinate transformations $\phi : \mathbb{R}^n \to \mathbb{R}^n$ act linearly on the Jet space $\mathcal{J}^k$ via pullbacks:
   $$(\phi^* f)(x) = f(\phi(x))$$
   The action generators $G_i \in SL(d, \mathbb{R})$ correspond to:
   - **Linear shears and rotations**: $(x, y) \mapsto (x + \epsilon y, y)$ or Givens rotations in $SO(2)$.
   - **Higher-order polynomial diffeomorphisms**: $(x, y) \mapsto (x + \epsilon y^2, y)$.
   - **Differential operators as nilpotent Lie algebra elements**:
     $$\partial_x = \begin{pmatrix} 0 & 1 & 0 & \dots \\ 0 & 0 & 0 & \dots \\ \vdots & \vdots & \vdots & \ddots \end{pmatrix} \in \mathfrak{sl}(d), \quad \partial_x^{k+1} = \mathbf{0}$$

4. **Certifying PDE Invariants & Obstructions**:
   - To prove that a differential relation holds (e.g., Cauchy-Riemann, harmonicity $\Delta u = 0$, integrability of a distribution via Frobenius' Theorem):
     The target mask projects onto the obstruction terms.
   - The RL agent searches for the Lie group transformation $P \in SL(d)$ that untangles the jet tensor into its canonical normal form (e.g., Darboux normal form for 1-forms, Jordan-Borel form for differential operators).

---

## 5. Bidirectional Semantic Dictionary Specification

To bridge high-speed RL search with human mathematical reasoning, every problem defines a `semantic_dictionary` in its JSON specification. The semantic dictionary is parsed by [`serrex.verifier`](file://___ROOT_SERREX_PATH___/src/serrex/verifier.py) to convert the winning generator sequence $W^* = [a_1, a_2, \dots, a_k]$ into a human-readable proof certificate.

### Semantic Dictionary Schema:
```json
"semantic_dictionary": {
  "domain": "Differential Geometry | Solvable Lie Algebras | Symplectic Topology | Harmonic Analysis",
  "statement": "Natural language proposition being verified",
  "coordinate_basis": [
    "Human readable names for each index 0..d-1 in the state matrix"
  ],
  "generator_meanings": {
    "G_0": "Identity operator I",
    "G_1": "Transvection T_{1,2}(+1): x -> x + y",
    "G_2": "Transvection T_{2,1}(+1): y -> y + x",
    "..."
  },
  "loss_semantics": "Explanation of what loss -> 0 physically/mathematically proves",
  "proof_template": "Step {step}: Applied {action_name} ({action_math}) -> defect reduced to {loss:.6e}"
}
```

---

## 6. Full JSON Specification Schema

LLMs and mathematical compilers must emit JSON files matching the complete specification:

```json
// Problem Statement: Let A and B be square matrices such that [A, [A, B]] = 0.
// Prove that the commutator [A, B] is nilpotent (Jacobson's Lemma / Borel Triangulation).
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
    [ /* G_1: Shear / Transvection */ ],
    "..."
  ],
  "semantic_dictionary": {
    "domain": "Lie Algebra Nilpotency",
    "statement": "If [A, [A, B]] = 0, then [A, B] is nilpotent.",
    "coordinate_basis": ["e_0", "e_1", "e_2", "e_3", "e_4", "e_5", "e_6", "e_7"],
    "generator_meanings": {
      "G_0": "Identity operator",
      "G_1": "Upper nilpotent transvection exp(e_{0,1})",
      "G_2": "Lower nilpotent transvection exp(e_{1,0})",
      "..."
    },
    "loss_semantics": "Vanishing lower-triangular Frobenius norm proves simultaneous triangulation, certifying nilpotency of [A,B].",
    "proof_template": "Step {step}: Applied {action_name} ({action_math}) -> Lie defect reduced to {loss:.6e}"
  }
}
```

---

## 7. Worked Example: Jet Space Discretization (Real Analysis Counterexample)

### Problem Statement:
Prove that every smooth function $f \in C^\infty(\mathbb{R}^2)$ satisfying $\partial_{xx} f + \partial_{yy} f = 0$ (harmonic) with non-degenerate Hessian $\det(\nabla^2 f) \ne 0$ can be rotated into canonical hyperbolic coordinates where the mixed derivative $\partial_{xy} f = 0$.

### Step-by-Step Compilation:
1. **Dimension & Order**:
   Choose 2nd-order Jet space $\mathcal{J}^2(\mathbb{R}^2)$, monomial basis:
   $$\mathcal{B} = \{1, x, y, x^2, xy, y^2\}$$
   Dimension $D = 6$. Embed into $d = 8$ with identity block $I_2$ in coordinates 6, 7.
2. **State Representation**:
   Represent the 2nd-order differential operator $L = \nabla^2$ as an $8 \times 8$ matrix acting on the coefficients of $\mathcal{B}$.
   - Scrambled initial operator $A_{\text{init}} = U A_0 U^{-1}$.
3. **Generators**:
   Action set contains $SO(2)$ Givens rotations in the $(x, y)$ coordinate plane and transvections $(x \mapsto x + \alpha y)$, which induce corresponding linear transformations on the quadratic monomials $\{x^2, xy, y^2\}$.
4. **Target Invariant**:
   `LOSS_SPECTRAL_DIAGONAL` on the quadratic sub-block. Vanishing off-diagonal elements certifies that $\partial_{xy} f = 0$.
5. **Semantic Dictionary**:
   Defines coordinates as `["1", "x", "y", "x^2", "xy", "y^2", "pad0", "pad1"]` and logs the exact rotation angles discovered by PPO.

---

## 8. CLI Solving & Verification Workflow

Serrex provides a **unified single-command solving pipeline** that ingests any JSON problem specification, compiles `.bin` and `.c` artifacts into the git-ignored `build/problems/` directory, executes vectorized PPO simulation with Go-Explore archiving, captures the winning certificate word, verifies the certificate in double precision (`np.float64`) down to machine precision ($< 10^{-10}$ defect), and exports the decompiled proof report:

```bash
# 1. One-shot solve any problem specification:
uv run serrex solve problems/putnam_1986_b6.json

# 2. Custom configuration options:
uv run serrex solve problems/putnam_1986_b6.json \
    --envs 1024 \
    --threads 16 \
    --timesteps 5000000 \
    --out build/problems/putnam_1986_b6_certificate.json

# 3. Standalone compilation to build/problems/ (no RL):
uv run serrex compile problems/putnam_1986_b6.json
```

> [!IMPORTANT]
> **Build Hygiene Rule**: Binary descriptor files (`*.bin`) and generated C code must **never** be committed to git. All generated artifacts (`.bin`, `.c`, and `_certificate.json`) are written exclusively into `build/problems/`.
