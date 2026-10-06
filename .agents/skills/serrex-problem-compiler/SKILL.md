---
name: serrex-problem-compiler
description: Translates mathematical problems (algebraic word problems, Lie varieties, geometric invariants, and jet space differential relations) into Serrex C data objects, reversible semantic dictionaries, and binary ProblemDescriptors for GPU Cayley graph navigation and proof certificate discovery.
---

# Serrex Problem Compiler & Mathematical Translation Skill

This skill guides an AI assistant or human researcher in translating natural language mathematical propositions, algebraic structures, geometric invariants, and infinite-dimensional analysis problems into ingestible Serrex C data objects, reversible semantic dictionaries, and binary `ProblemDescriptor` files (`.bin`).

It incorporates the theoretical foundations of **Gröbner–Shirshov bases**, **confluent term rewriting**, **Poincaré–Birkhoff–Witt (PBW) theory**, **Ado's representation theorem**, and **Knuth–Bendix completion on Cayley graphs of automatic groups**. All mathematical concepts and matrix algorithms are fully self-contained in this skill.

---

## 1. Operational Paradigm: GPU Swarm Search on Cayley Graphs

Serrex operates on the **Instance Solver Paradigm** (analogous to DeepMind's AlphaTensor and AlphaDev):
1. A specific mathematical problem is compiled into an 18,496-byte 64-byte aligned binary descriptor (`build/problems/problem.bin`) alongside a reversible JSON specification (`problem.json`).
2. Serrex executes hyper-optimized **CUDA Swarm Search / Wide Beam GEMM Expansion** exploring the Cayley graph $\Gamma(G, S)$ or Lie variety $\mathcal{V} \subset GL(d, \mathbb{R})$ at $>290\text{M}$ states per second on GPU.
3. The **mathematical proof certificate** is the discovered sequence of discrete Lie group generators (the word trajectory $W^* = G_{a_k} \cdots G_{a_1}$) that drives the Lie defect functional to machine zero ($< 10^{-6}$).
4. The **verifier** (`serrex.verifier`) replays $W^*$ in double precision (`np.float64`) down to $< 10^{-10}$ defect and consumes the problem's `semantic_dictionary` to decompile the matrix trajectory into a human-readable, step-by-step mathematical proof certificate.

---

## 2. Mathematical Feasibility & Suitability Gate (Negative Classification)

> [!IMPORTANT]
> **GATE CHECK REQUIRED BEFORE COMPILATION**
> An LLM or compiler MUST evaluate every candidate mathematical proposition against the following 5 rejection criteria before generating any Serrex data structures. If a proposition violates any criterion, it **CANNOT** be faithfully solved by Serrex and must be rejected with the standardized rejection report.

### Rejection Criteria

1. **Criterion 1: Universal Induction over Arbitrary Parameter $n$ ($\forall n \in \mathbb{N}$)**
   - **Why Infeasible**: Serrex is a numerical instance solver on fixed finite-dimensional vector spaces ($d \in \{8, 16\}$). It navigates concrete numerical orbits in $\mathbb{R}^{d \times d}$. It cannot execute symbolic induction hypotheses across arbitrary $n$.
   - **Example Violations**:
     - *"Prove that for all $n \ge 1$, $\det(A^n) = (\det A)^n$."*
     - *"Prove that every finite group of odd order is solvable (Feit-Thompson for general $n$)."*
     - *"Prove that the Fibonacci sequence satisfies Cassini's identity for all $n$."*
   - **Action**: REJECT.
   - *Exception / Reduction Rule*: If the user or problem restricts the claim to an explicit, fixed dimension (e.g., $n = 4$ or $n = 8$), the instance CAN be compiled.

2. **Criterion 2: Non-Linear Group Presentations & Undecidable Word Problems**
   - **Why Infeasible**: By the **Novikov-Boone** and **Adian-Rabin** theorems, the word problem for general finitely presented groups $\langle X \mid R \rangle$ is undecidable. Furthermore, groups lacking faithful finite-dimensional linear representations $\rho: G \hookrightarrow GL(d, \mathbb{R})$ cannot be embedded into Serrex's matrix state space without collapsing distinct elements to identical matrices or violating group relations.
   - **Example Violations**:
     - Higman's 4-generator group: $\langle a,b,c,d \mid a^b = a^2, b^c = b^2, c^d = c^2, d^a = d^2 \rangle$ (infinite, simple, no non-trivial finite-dimensional representations).
     - Free Burnside groups $B(m, n)$ for odd exponent $n \ge 665$ (infinite torsion groups, non-linear).
     - Boone-Novikov groups with computationally undecidable word problems.
   - **Action**: REJECT.

3. **Criterion 3: Modular, Finite-Field ($\mathbb{F}_p$), and $p$-Adic Field Arithmetic**
   - **Why Infeasible**: Serrex navigates continuous Lie groups over $\mathbb{R}$ equipped with Euclidean and Frobenius metrics $\| \cdot \|_F$. Finite fields $\mathbb{F}_p$, cyclic quotient rings $\mathbb{Z}/n\mathbb{Z}$, and non-archimedean fields $\mathbb{Q}_p$ exhibit discrete cyclical wrap-around and ultrametric topologies where continuous Lie actions and descent gradients do not exist.
   - **Example Violations**:
     - *"Prove that $a^{p-1} \equiv 1 \pmod p$ for prime $p$."*
     - *"Solve elliptic curve discrete logarithms over $\mathbb{F}_{2^{255}-19}$."*
     - *"Prove Hensel's lemma over 7-adic integers $\mathbb{Z}_7$."*
   - **Action**: REJECT.

4. **Criterion 4: Infinite-Dimensional Non-Jet Systems**
   - **Why Infeasible**: Functional analysis problems on infinite-dimensional Banach/Hilbert spaces ($L^2(\Omega), H^1_0(\Omega)$) can only be compiled if their differential invariants localize into a finite $k$-th order Jet space $\mathcal{J}^k(\mathbb{R}^n)$ or finite-dimensional Lie algebra. Global PDE boundary-value problems on arbitrary domains without polynomial localization cannot be compiled.
   - **Example Violations**:
     - *"Prove global existence and uniqueness of 3D Navier-Stokes on arbitrary domains."*
     - *"Prove that the spectrum of the Laplacian on an arbitrary compact manifold is discrete."*
   - **Action**: REJECT unless the user explicitly formulates local jet-space invariants $\mathcal{J}^k$ around a point.

5. **Criterion 5: Non-Invertible / Singular Projective Formulations**
   - **Why Infeasible**: All 15 action generators $G_0 \dots G_{14}$ must be strictly invertible Lie group elements ($\det(G_i) \neq 0$). Formulations requiring singular projection matrices ($P^2 = P, \det(P) = 0$) or rank annihilation are invalid because invertible Lie groups cannot reduce rank ($Y M \ne \mathbf{0}$ for non-zero $M$).
   - **Action**: REJECT or reformulate using invertible conjugation/transvection actions.

### Standard Rejection Report Template

If a proposition violates any criterion above, the compiler MUST return:
```markdown
### Serrex Suitability Rejection Report
- **Problem Statement**: <quoted text>
- **Rejection Reason**: Violates Criterion <X> (<Criterion Name>)
- **Mathematical Justification**: <Detailed explanation of why Serrex's Lie/Cayley engine over R cannot model this structure>
- **Instance Reduction Available?**: [Yes / No]
  - If Yes: "The problem can be compiled if restricted to the concrete instance <e.g., fixed n = 4, d = 8>."
  - If No: "This problem requires symbolic meta-reasoning, non-archimedean arithmetic, or undecidable group theory."
```

---

## 3. Mathematical Foundations: Cayley Graphs, Lie Varieties & Confluence

When a problem passes the suitability gate, it is mapped to a discrete trajectory problem on a Cayley graph $\Gamma(G, S)$ or Lie variety $\mathcal{V} \subset \mathbb{R}^{d \times d}$.

### A. The Cayley Graph Formulation
- Given a finitely presented group $G = \langle X \mid R \rangle$ with symmetrized alphabet $A = X \cup X^{-1}$.
- By selecting a faithful linear representation $\rho: G \hookrightarrow GL(d, \mathbb{R})$, every group element $g \in G$ corresponds to a unique matrix $\rho(g) \in GL(d, \mathbb{R})$.
- The action generators $S = \{G_0, G_1, \dots, G_{14}\} \subset GL(d, \mathbb{R})$ define directed edges in the Cayley graph $\Gamma(G, S)$:
  $$M \xrightarrow{G_a} G_a M \quad (\text{left multiplication})$$
- **Word Problem Reduction**: A word $w \in A^*$ represents the trivial element $1_G$ if and only if its matrix realization $\rho(w)$ reduces to $I_d$.
- **Geodesic Fellow-Traveler Property**: In automatic groups, geodesics fellow-travel with a bounded constant $k$:
  $$d(\overline{u(i)}, \overline{v(i)}) \le k$$
  This property guarantees that word differences $WD(G, A, u, v) = \{\overline{u(i)}^{-1}\overline{v(i)}\}$ remain in a finite ball around the identity, ensuring that the Cayley graph contains short, directed paths to the identity without dead-end trapping.

### B. Gröbner–Shirshov Bases & Normal Forms
- In free associative algebras $k\langle X \rangle$ or free Lie algebras $\mathcal{L}(X)$, defining relations $S = \{u_i - v_i\}$ yield confluent rewriting systems via the **Composition-Diamond Lemma**:
  - Ambiguities (critical pairs) arise from intersection compositions ($w = \bar{f}b = a\bar{g}$) and inclusion compositions ($w = \bar{f} = a\bar{g}b$).
  - When all ambiguities resolve, the set of irreducible Lyndon–Shirshov words $\operatorname{Irr}(S^c)$ forms a unique canonical linear basis.
- **Lyndon–Shirshov Words & PBW Bases**: A Lie algebra $\mathfrak{g} = \mathcal{L}(X \mid R)$ embeds into its universal enveloping algebra $U(\mathfrak{g})$. The PBW basis is linearly generated by non-associative Lyndon–Shirshov words.
- **Ado's Theorem**: Every finite-dimensional Lie algebra over $\mathbb{R}$ admits a faithful finite-dimensional matrix representation $\rho: \mathfrak{g} \to \mathfrak{gl}(d, \mathbb{R})$.
- **Lie's & Engel's Theorems (Borel Triangulation)**: If $\mathfrak{g}$ is solvable or nilpotent, there exists a basis in which $\rho(\mathfrak{g})$ consists entirely of upper-triangular matrices. Proving nilpotency or solvability is equivalent to discovering the similarity transformation $P \in SL(d)$ that simultaneously triangularizes the generators:
  $$\|\operatorname{lower\_tri}(P A P^{-1})\|_F^2 + \|\operatorname{lower\_tri}(P B P^{-1})\|_F^2 = 0$$

---

## 4. The 4 Certified Problem Archetypes

Every valid problem compiles into exactly one of these 4 certified archetypes:

| Archetype | Mathematical Domain | State Representation | Action Transformation | Loss Mode | Target Invariant Variety $\mathcal{V}$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Lie Solvability / Borel Triangulation** | Solvable/nilpotent Lie algebras, Jacobson's Lemma, Engel's Theorem | Pair $(A, B) \in \mathbb{R}^{d \times d} \times \mathbb{R}^{d \times d}$ | Conjugacy: $(P A P^{-1}, P B P^{-1})$ with $P \in SL(d)$ | `LOSS_LIE_SOLVABILITY` (0) | $\|\operatorname{lower\_tri}(A)\|_F^2 + \|\operatorname{lower\_tri}(B)\|_F^2 = 0$ (simultaneous triangulation) |
| **2. Symplectic Invariant Recovery** | Coupled Hamiltonians, oscillator decoupling, symplectomorphisms | Frame $S \in \mathbb{R}^{2n \times 2n}$ | Left-multiplication: $S \leftarrow G S$ with $G \in Sp(2n)$ | `LOSS_SYMPLECTIC_IDENTITY` (1) with mask $\Omega$ | $\|S^T \Omega S - \Omega\|_F^2 + \|\operatorname{off\_diag}(S)\|_F^2 = 0$ |
| **3. Word Problem / Cayley Geodesic** | Knot invariants, braid reductions, discrete group presentations | Word state $W \in \mathbb{R}^{d \times d}$ | Left-multiplication: $W \leftarrow G_a W$ ($G_a \in \text{ISA}$) | `LOSS_SYMPLECTIC_IDENTITY` (1) with mask $I_d$ | $\|W - I_d\|_F^2 = 0$ (geodesic reduction to identity) |
| **4. Simultaneous Spectral Diagonalization & Jet Invariants** | Commuting observables $[A, B] = 0$, Jet spaces $\mathcal{J}^k(M)$, Fourier characters, PDE invariants | Pair $(A, B)$ or operator $A$ | Conjugacy: $(P A P^{-1}, P B P^{-1})$ with $P \in SL(d)$ | `LOSS_SPECTRAL_DIAGONAL` (3) | $\|\operatorname{off\_diag}(A)\|_F^2 + \|\operatorname{off\_diag}(B)\|_F^2 = 0$ (joint eigenbasis discovery) |

---

## 5. The 14-Generator Synthesis Algorithm (7-Slot Architecture)

> [!IMPORTANT]
> **HOW TO SYNTHESIZE THE 14 GENERATORS**
> Serrex requires strictly **15 generators** ($G_0 \dots G_{14}$):
> - $G_0$ is always the Identity ($I_d$).
> - There are **7 forward actions** and **7 exact inverse actions**:
>   $$G_{2k} = G_{2k-1}^{-1} \quad (k \in \{1, \dots, 7\})$$
> - The `inverse_table` is ALWAYS strictly:
>   `[0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13]`

### The 7-Slot Generator Allocation Algorithm

Most mathematical statements provide only 2 or 3 primitive generators (e.g. Free group $F_2 = \langle a, b \rangle$, Braid group $B_4 = \langle \sigma_1, \sigma_2, \sigma_3 \rangle$, or a matrix pair $A, B$). Follow this deterministic algorithm to allocate the 7 forward generator slots:

```
Slot 1 (G_1): Primitive generator g_1
Slot 2 (G_3): Primitive generator g_2
Slot 3 (G_5): Primitive generator g_3 (if available) OR Commutator [g_1, g_2]
Slot 4 (G_7): Commutator [g_1, g_2] = g_1 g_2 g_1^-1 g_2^-1 OR Composite g_1 g_2
Slot 5 (G_9): Conjugate / Exchange move g_1 g_2 g_1^-1 OR Composite g_2 g_1
Slot 6 (G_11): Garside / Central element Delta OR Givens rotation R(pi/4)
Slot 7 (G_13): Square power g_1^2 OR Diagonal Cartan scaling D(2)
```

### Mathematical Rationale for Slot Fillers:
1. **Commutators $[g_1, g_2]$**: Adding commutators creates *geodesic shortcuts* across the derived subgroup $[G, G]$, dramatically reducing Cayley graph diameter and preventing shallow search trapping.
2. **Conjugate / Exchange Moves $g_1 g_2 g_1^{-1}$**: In knot and braid theory (Birman–Menasco / Garside theory), exchange moves enable isotopy transitions between conjugacy classes without increasing strand number.
3. **Fundamental / Garside Elements $\Delta$**: Macro-step rotations (such as the braid half-twist $\Delta = \sigma_1 \sigma_2 \sigma_1$) allow large jumps across the group lattice.
4. **Coordinate Transvections & Rotations**: In Lie algebras, transvections $I + e_i e_j^T$ and Givens rotations span the tangent space $\mathfrak{sl}(d, \mathbb{R})$, ensuring reachability of the canonical Borel or diagonal form.

---

### Analytical Inverse Formulas (Exact Inverses Without Inversion Algorithms)

To prevent numerical inversion errors, 8B LLMs should use these exact analytical inverse formulas:

| Generator Type | Forward Formula $G_{\text{fwd}}$ | Exact Inverse Formula $G_{\text{inv}}$ | Analytical Verification |
| :--- | :--- | :--- | :--- |
| **Elementary Transvection** | $T_{i, j}(\alpha) = I_d + \alpha e_i e_j^T \quad (i \ne j)$ | $T_{i, j}(-\alpha) = I_d - \alpha e_i e_j^T$ | $(I + \alpha e_i e_j^T)(I - \alpha e_i e_j^T) = I$ since $e_j^T e_i = 0$ |
| **Givens Rotation** | $R_{i, j}(\theta) = \begin{pmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{pmatrix}$ in $(i, j)$ plane | $R_{i, j}(-\theta) = R_{i, j}(\theta)^T = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}$ | Orthogonal: $R^T R = I$ |
| **Cartan Diagonal Scaling** | $D_i(\lambda) = \operatorname{diag}(1, \dots, \lambda, 1/\lambda, \dots, 1)$ | $D_i(1/\lambda) = \operatorname{diag}(1, \dots, 1/\lambda, \lambda, \dots, 1)$ | Diagonal multiplication: $\lambda \cdot \frac{1}{\lambda} = 1$ |
| **Symplectic Upper Shear** | $S(A) = \begin{pmatrix} I_n & A \\ 0 & I_n \end{pmatrix} \quad (A = A^T)$ | $S(-A) = \begin{pmatrix} I_n & -A \\ 0 & I_n \end{pmatrix}$ | Block multiplication: $A + (-A) = 0$ |
| **Sanov Free Generator A** | $A = \begin{pmatrix} 1 & 2 \\ 0 & 1 \end{pmatrix} \oplus I_{d-2}$ | $A^{-1} = \begin{pmatrix} 1 & -2 \\ 0 & 1 \end{pmatrix} \oplus I_{d-2}$ | Integer unimodular: $\det(A) = 1$ |
| **Sanov Free Generator B** | $B = \begin{pmatrix} 1 & 0 \\ 2 & 1 \end{pmatrix} \oplus I_{d-2}$ | $B^{-1} = \begin{pmatrix} 1 & 0 \\ -2 & 1 \end{pmatrix} \oplus I_{d-2}$ | Integer unimodular: $\det(B) = 1$ |

---

## 6. Representation Theory Cookbook: Concrete Matrix Templates

When translating problems, embed abstract mathematical elements directly into the following explicit $8 \times 8$ or $16 \times 16$ matrix templates.

### Recipe 1: Free Groups $F_2 \hookrightarrow SL(2, \mathbb{Z}) \hookrightarrow SL(8, \mathbb{R})$
By the Sanov theorem, the subgroup generated by:
$$a = \begin{pmatrix} 1 & 2 \\ 0 & 1 \end{pmatrix}, \quad b = \begin{pmatrix} 1 & 0 \\ 2 & 1 \end{pmatrix}$$
is freely isomorphic to $F_2$.

**Full $8 \times 8$ Matrix for $G_1$ (Generator $a$)**:
```json
[
  [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
  [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
  [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
]
```
**Full $8 \times 8$ Matrix for $G_2$ (Inverse $a^{-1}$)**:
```json
[
  [1.0,-2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
  [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
  [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
]
```
**Full $8 \times 8$ Matrix for $G_3$ (Generator $b$)**:
```json
[
  [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  [2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
  [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
  [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
]
```

---

### Recipe 2: Artin Braid Groups $B_4 \hookrightarrow GL(4, \mathbb{R}) \hookrightarrow GL(8, \mathbb{R})$
Using the unreduced Burau representation at $t = -1$:
$$\sigma_i = I_4 + e_i(e_i - e_{i+1})^T$$
- $\sigma_1 = \begin{pmatrix} 1 & -1 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}, \quad \sigma_1^{-1} = \begin{pmatrix} 1 & 1 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}$
- $\sigma_2 = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & -1 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}, \quad \sigma_2^{-1} = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 1 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}$
- $\sigma_3 = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & -1 \\ 0 & 0 & 0 & 1 \end{pmatrix}, \quad \sigma_3^{-1} = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & 1 \\ 0 & 0 & 0 & 1 \end{pmatrix}$

Embed into $8 \times 8$ with lower-right identity block $I_4$.

---

### Recipe 3: Solvable & Nilpotent Lie Algebras ($\mathfrak{g} \hookrightarrow \mathfrak{gl}(d, \mathbb{R})$)
For solvable algebras, actions are elementary transvections and Cartan scalings:
- **$G_1$: Upper Transvection $T_{0,1}(+1)$**:
  $G_1[0][1] = 1.0$, diagonal $= 1.0$, all other entries $= 0.0$.
  Inverse $G_2$: $G_2[0][1] = -1.0$.
- **$G_3$: Lower Transvection $T_{1,0}(+1)$**:
  $G_3[1][0] = 1.0$, diagonal $= 1.0$, all other entries $= 0.0$.
  Inverse $G_4$: $G_4[1][0] = -1.0$.
- **$G_5$: Upper Transvection $T_{1,2}(+1)$**:
  $G_5[1][2] = 1.0$, diagonal $= 1.0$, all other entries $= 0.0$.
  Inverse $G_6$: $G_6[1][2] = -1.0$.
- **$G_7$: Lower Transvection $T_{2,1}(+1)$**:
  $G_7[2][1] = 1.0$, diagonal $= 1.0$, all other entries $= 0.0$.
  Inverse $G_8$: $G_8[2][1] = -1.0$.
- **$G_9$: Upper Transvection $T_{2,3}(+1)$**:
  $G_9[2][3] = 1.0$, diagonal $= 1.0$, all other entries $= 0.0$.
  Inverse $G_{10}$: $G_{10}[2][3] = -1.0$.
- **$G_{11}$: Givens Rotation $R_{0,1}(\pi/4)$**:
  $c = \cos(\pi/4) \approx 0.70710678, s = \sin(\pi/4) \approx 0.70710678$:
  $G_{11}[0][0] = c, G_{11}[0][1] = s, G_{11}[1][0] = -s, G_{11}[1][1] = c$.
  Inverse $G_{12}$: $G_{12}[0][1] = -s, G_{12}[1][0] = s$.
- **$G_{13}$: Cartan Scaling $D_0(2)$**:
  $G_{13}[0][0] = 2.0, G_{13}[1][1] = 0.5$, other diagonals $= 1.0$.
  Inverse $G_{14}$: $G_{14}[0][0] = 0.5, G_{14}[1][1] = 2.0$.

---

### Recipe 4: Symplectic Group $Sp(8, \mathbb{R})$
Canonical symplectic form:
$$\Omega = \begin{pmatrix} 0 & I_4 \\ -I_4 & 0 \end{pmatrix}$$
Coordinates: $(q_0, q_1, q_2, q_3, p_0, p_1, p_2, p_3)$.
- **$G_1$: Coordinate Transvection $T_{q_0, q_1}(+1)$**:
  $q_0 \leftarrow q_0 + q_1 \implies G_1[0][1] = 1.0$
  $p_1 \leftarrow p_1 - p_0 \implies G_1[5][4] = -1.0$
  Inverse $G_2$: $G_2[0][1] = -1.0, G_2[5][4] = 1.0$.
- **$G_3$: Coordinate Transvection $T_{q_1, q_2}(+1)$**:
  $q_1 \leftarrow q_1 + q_2 \implies G_3[1][2] = 1.0$
  $p_2 \leftarrow p_2 - p_1 \implies G_3[6][5] = -1.0$
  Inverse $G_4$: $G_4[1][2] = -1.0, G_4[6][5] = 1.0$.
- **$G_5$: Coordinate Transvection $T_{q_2, q_3}(+1)$**:
  $q_2 \leftarrow q_2 + q_3 \implies G_5[2][3] = 1.0$
  $p_3 \leftarrow p_3 - p_2 \implies G_5[7][6] = -1.0$
  Inverse $G_6$: $G_6[2][3] = -1.0, G_6[7][6] = 1.0$.
- **$G_7$: Momentum Kick $K_0(+1)$**:
  $p_0 \leftarrow p_0 + q_0 \implies G_7[4][0] = 1.0$
  Inverse $G_8$: $G_8[4][0] = -1.0$.
- **$G_9$: Momentum Kick $K_1(+1)$**:
  $p_1 \leftarrow p_1 + q_1 \implies G_9[5][1] = 1.0$
  Inverse $G_{10}$: $G_{10}[5][1] = -1.0$.
- **$G_{11}$: Squeezing Transvection $S_{0,1}(+1)$**:
  $q_0 \leftarrow q_0 + p_1 \implies G_{11}[0][5] = 1.0$
  $q_1 \leftarrow q_1 + p_0 \implies G_{11}[1][4] = 1.0$
  Inverse $G_{12}$: $G_{12}[0][5] = -1.0, G_{12}[1][4] = -1.0$.
- **$G_{13}$: Phase Rotation $R_0(\pi/4)$ in $(q_0, p_0)$ plane**:
  $c \approx 0.70710678, s \approx 0.70710678$:
  $G_{13}[0][0] = c, G_{13}[0][4] = s, G_{13}[4][0] = -s, G_{13}[4][4] = c$.
  Inverse $G_{14}$: $G_{14}[0][4] = -s, G_{14}[4][0] = s$.

---

### Recipe 5: Infinite Functions via Jet Spaces ($\mathcal{J}^k(C^\infty(\mathbb{R}^n))$)
Any smooth function $f(x, y)$ in the neighborhood of the origin is represented up to order $k$ by its Taylor jet:
$$j^k f(0) = \sum_{p+q \le k} \frac{1}{p! q!} \frac{\partial^{p+q} f}{\partial x^p \partial y^q}(0) \, x^p y^q$$
- **Dimension $D = \binom{n+k}{k}$**:
  - $n = 2, k = 2 \implies D = 6$: Monomial basis $\mathcal{B} = \{1, x, y, x^2, xy, y^2\}$. Padded to $d = 8$ with $I_2$.
  - $n = 2, k = 3 \implies D = 10$: Monomial basis $\mathcal{B} = \{1, x, y, x^2, xy, y^2, x^3, x^2 y, x y^2, y^3\}$. Padded to $d = 16$ with $I_6$.
- **Differential Operators as Nilpotent Matrices**:
  $\partial_x$ and $\partial_y$ act as shift operators on monomial coefficients:
  $$\partial_x(x^p y^q) = p \, x^{p-1} y^q \implies \partial_x^{k+1} = \mathbf{0}$$
  In $\mathcal{B}_2 = \{1, x, y, x^2, xy, y^2\}$:
  $$\partial_x = \begin{pmatrix} 0 & 1 & 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 2 & 0 & 0 \\ 0 & 0 & 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 & 0 & 0 \end{pmatrix}$$

---

## 7. Controlled Non-Abelian Scrambling Algorithm (Step-by-Step for 8B Models)

> [!CAUTION]
> **NEVER SUBMIT STEP-0 TRIVIAL PROBLEMS**
> Serrex will fail or reject problems if the initial state already satisfies the target condition ($\text{Loss}(0) = 0$). You must scramble the canonical state!

Follow this exact recipe to compute the scrambled initial matrices:

1. **Construct the Canonical Ground State**:
   - For Archetype 1 (Lie Solvability): Construct canonical upper-triangular pair $(A_0, B_0)$.
   - For Archetype 3 (Word Problem): Ground state is Identity $W_0 = I_d$.
   - For Archetype 2 (Symplectic Recovery): Construct canonical symplectic frame $S_0$.
   - Verify that $\text{Loss}(0) = 0.0$ on the ground state.

2. **Pick a 4-to-6 Step Scrambling Word**:
   Select non-commuting forward actions that thoroughly mix coordinates:
   $$W_{\text{scramble}} = [G_1, G_3, G_5, G_1]$$

3. **Compute the Scrambling Matrix $U$**:
   $$U = G_1 \cdot G_3 \cdot G_5 \cdot G_1$$

4. **Apply Scrambling Transformation**:
   - For Conjugacy (`TRANSFORM_CONJUGACY_PAIR`):
     $$A_{\text{init}} = U \cdot A_0 \cdot U^{-1}, \quad B_{\text{init}} = U \cdot B_0 \cdot U^{-1}$$
   - For Left Multiplication (`TRANSFORM_LEFT_MULT`):
     $$W_{\text{init}} = U \cdot W_0 = U \cdot I_d = U$$

5. **Verify Scrambled Defect**:
   Ensure initial loss is well above machine noise:
   $$\text{Loss}(W_{\text{init}}) \ge 0.05$$
   Set `canonical_a` to $A_{\text{init}}$ (or $W_{\text{init}}$).

---

## 8. Bidirectional Semantic Dictionary Specification

The `semantic_dictionary` translates the winning generator sequence $W^* = [a_1, a_2, \dots, a_k]$ into a human-readable proof certificate.

### Semantic Dictionary Schema:
```json
"semantic_dictionary": {
  "domain": "Solvable Lie Algebras | Differential Geometry | Symplectic Topology | Knot Theory",
  "statement": "Natural language proposition being certified",
  "coordinate_basis": [
    {
      "index": 0,
      "symbol": "e_0",
      "meaning": "Monomial 1 / Basis vector e_0"
    },
    "..."
  ],
  "generator_meanings": {
    "G_0": "Identity operator (NOOP)",
    "G_1": "Transvection T_{1,2}(+1): x -> x + y",
    "G_2": "Inverse transvection T_{1,2}(-1): x -> x - y",
    "..."
  },
  "target_invariant_meaning": "Explanation of what loss -> 0 physically/mathematically proves",
  "proof_decompilation_template": "Step {step}: Applied {action} ({meaning}) -> Defect reduced to {loss:.6f}"
}
```

---

## 9. Full JSON Specification Schema & Worked Reference Templates

### Worked Example 1: Symplectic Identity Recovery (`problems/putnam_1986_b6.json`)
```json
// Problem Statement (Putnam 1986 B6):
// Let A, B, C, D be n x n matrices with real entries such that AB^T and CD^T are symmetric,
// and AD^T - BC^T = I. Prove that A^T D - C^T B = I.
{
  "problem_id": 198602,
  "name": "putnam_1986_b6_symplectic_identity_dim8",
  "active_dim": 8,
  "transform_type": "TRANSFORM_LEFT_MULT",
  "loss_mode": "LOSS_SYMPLECTIC_IDENTITY",
  "max_steps": 64,
  "is_instance": 1,
  "inverse_table": [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13],
  "canonical_a": [
    [ 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0 ],
    [ 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0 ],
    [ 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0 ],
    [ 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 ],
    [ 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0 ],
    [-1.0, 0.0, 0.0, 0.0,-2.0, 1.0, 0.0, 0.0 ],
    [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0 ],
    [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 ]
  ],
  "canonical_b": [
    [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 ],
    [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 ],
    [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 ],
    [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 ],
    [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 ],
    [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 ],
    [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 ],
    [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 ]
  ],
  "target_mask": [
    [  0.0,  0.0,  0.0,  0.0,  1.0,  0.0,  0.0,  0.0 ],
    [  0.0,  0.0,  0.0,  0.0,  0.0,  1.0,  0.0,  0.0 ],
    [  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0,  0.0 ],
    [  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0 ],
    [ -1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
    [  0.0, -1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
    [  0.0,  0.0, -1.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
    [  0.0,  0.0,  0.0, -1.0,  0.0,  0.0,  0.0,  0.0 ]
  ],
  "generators": [
    [ /* G_0: Identity 8x8 */ ],
    [ /* G_1: Symplectic coordinate transvection */ ],
    [ /* G_2: Inverse coordinate transvection */ ],
    [ "..." ]
  ],
  "semantic_dictionary": {
    "domain": "Symplectic Topology",
    "statement": "If M in Sp(2n, R), then M^T in Sp(2n, R) (Putnam 1986 B6).",
    "coordinate_basis": [
      { "index": 0, "symbol": "q_1", "meaning": "Canonical coordinate q_1" },
      { "index": 4, "symbol": "p_1", "meaning": "Canonical conjugate momentum p_1" }
    ],
    "generator_meanings": {
      "G_0": "Identity operator",
      "G_1": "Symplectic shear in (q_1, p_1) plane"
    },
    "target_invariant_meaning": "Vanishing defect ||M^T Omega M - Omega||_F^2 certifies symplectic orthogonality.",
    "proof_decompilation_template": "Step {step}: Apply {action} -> Defect drops to {loss:.6f}"
  }
}
```

---

## 10. The 7-Step LLM Translation Protocol (Algorithmic Checklist for 8B LLMs)

When translating an unstructured mathematical prompt into a Serrex problem, execute this exact sequence:

1. **Step 1: Feasibility Gate Evaluation**
   - Run the 5 Rejection Criteria from Section 2.
   - If any violation is detected, output the standard Rejection Report and STOP immediately.

2. **Step 2: Archetype Selection**
   - Select exactly 1 of the 4 archetypes (Section 4):
     - Lie triangulation $\implies$ `TRANSFORM_CONJUGACY_PAIR`, `LOSS_LIE_SOLVABILITY`
     - Symplectic form recovery $\implies$ `TRANSFORM_LEFT_MULT`, `LOSS_SYMPLECTIC_IDENTITY`, mask $\Omega$
     - Word problem / identity $\implies$ `TRANSFORM_LEFT_MULT`, `LOSS_SYMPLECTIC_IDENTITY`, mask $I_d$
     - Commuting / spectral $\implies$ `TRANSFORM_CONJUGACY_PAIR`, `LOSS_SPECTRAL_DIAGONAL`

3. **Step 3: Linear Representation Selection & Embedding**
   - Select the exact Representation Recipe from Section 6 (Sanov for Free Groups, Burau for Braids, Transvections for Lie algebras, Symplectic matrices for $Sp(2n)$).

4. **Step 4: Dimension Allocation & Identity Padding**
   - Set `active_dim`: 8 (if underlying dimension $\le 8$) or 16 (if underlying dimension $\le 16$).
   - Pad the sub-dimensional matrices with identity blocks $I_{d-k}$ in the lower-right corner.

5. **Step 5: 7-Slot Generator Synthesis & Analytical Inverses**
   - Construct exactly 15 matrices ($G_0 \dots G_{14}$).
   - Set $G_0 = I_d$.
   - Populate the 7 forward slots ($G_1, G_3, G_5, G_7, G_9, G_{11}, G_{13}$) using the 7-Slot Algorithm (Section 5).
   - Compute the 7 inverse slots ($G_2, G_4, G_6, G_8, G_{10}, G_{12}, G_{14}$) using the Analytical Inverse Formulas.
   - Set `inverse_table`: `[0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13]`.

6. **Step 6: Canonical Ground State & Controlled Scrambling**
   - Construct canonical ground truth matrices $(A_0, B_0)$ or $W_0 = I_d$ satisfying $\text{Loss}(0) = 0$.
   - Execute the 5-step Scrambling Algorithm (Section 7) with a word of length 4 to 6.
   - Verify that initial scrambled loss $\operatorname{Loss}_{\text{init}} \ge 0.05$.

7. **Step 7: Semantic Dictionary & JSON Output Validation**
   - Populate `semantic_dictionary` with coordinates, generator meanings, and proof templates.
   - Add the top-of-file comment `// Problem Statement: ...`.
   - Validate JSON syntax.

---

## 11. CLI Solving & Verification Workflow

To solve and certify a compiled problem:

```bash
# 1. One-shot GPU solve & verify:
uv run serrex solve problems/<problem_name>.json

# 2. Standalone compilation to binary descriptor (build/problems/*.bin):
uv run serrex compile problems/<problem_name>.json
```

> [!IMPORTANT]
> **Build Hygiene Rule**: Binary descriptor files (`*.bin`) and generated C code must **never** be committed to git. All generated artifacts (`.bin`, `.c`, and `_certificate.json`) are written exclusively into `build/problems/`.
