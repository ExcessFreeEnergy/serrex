---
name: serrex-problem-compiler
description: Translates finite-dimensional mathematical problems (algebraic word problems, finite-dimensional Lie varieties, symplectic geometry, finite-state automata, transformation monoids, and permutation groups) into Serrex JSON specs, reversible semantic dictionaries, and binary ProblemDescriptors for GPU Cayley graph navigation and proof certificate discovery.
---

# Serrex Problem Compiler & Mathematical Translation Skill

This skill guides an AI assistant or researcher in translating **faithfully encodable, finite-dimensional** mathematical problems into ingestible Serrex JSON specifications (`problems/*.json`), reversible semantic dictionaries, and binary `ProblemDescriptor` files (`.bin`).

---

## 1. Operational Paradigm & Actual Engine Capabilities

Serrex operates on the **Instance Solver Paradigm**:
1. A finite-dimensional mathematical instance (`problem.json`) is compiled into an aligned binary descriptor (`build/problems/<name>.bin` + `build/gen/<name>.c` for `active_dim <= 16`, or validated directly for GPU execution when `active_dim > 16`).
2. Serrex executes GPU **CUDA Swarm Search** over the directed Cayley graph / digraph $\Gamma(S)$:
   - **Warp-cooperative matrix paths** (`d in {8, 16}`): zero-spill register-resident matrix actions up to `MAX_GENS = 64`.
   - **Batched cuBLAS general matrix path** (`2 <= d <= 64`, including `d = 32, 48, 64`): full dense `d x d` support up to `MAX_MAT_DIM = 64`, `MAX_GENS = 64`.
   - **Warp-cooperative discrete vector path** (`2 <= d <= 256`, `TRANSFORM_DISCRETE_VECTOR`): finite-state automata, permutations, Rubik's cubes, and transformation monoids via `uint8` LUT composition.
3. A **constructive solution certificate** is a generator word $W^* = [a_1, a_2, \dots, a_k]$ driving the verified defect to `< 1e-4` (double-precision replay in `serrex.verifier`).
4. A **refutation certificate** (`REFUTATION_CERTIFIED`) is ONLY valid when `serrex.verifier` proves an **exact analytical invariant obstruction** (non-real Schur eigenvalues, non-commuting observables `[A, B] != 0`, defective Jordan blocks, non-rational eigenvalues under strictly rational $GL(d,\mathbb{Q})$ generators, non-nilpotent commutator `[A, B]` preventing Borel triangulation, or $\det / Sp(2n)$ metric invariance when all generators preserve $\det=1$ / $\Omega$) **and that obstruction is mathematically equivalent to the stated conclusion**.

---

## 2. Strict Mathematical Feasibility & Suitability Gate

> [!IMPORTANT]
> **GATE CHECK REQUIRED BEFORE COMPILATION**
> Every candidate problem MUST pass **all 5 criteria** below. **NEVER** fabricate a small $2\times 2$ or $4\times 4$ matrix "proxy" (or pad a small block with $I_{d-k}$) just to trigger a preflight check or make an unencodable theorem compile.

### Rejection Criteria

1. **Universal Quantification over Arbitrary $n$ ($\forall n \in \mathbb{N}$)**
   - Serrex is a finite-dimensional instance solver (`d <= 64` for matrices, `d <= 256` for discrete vectors). It cannot prove symbolic $\forall n$ induction statements unless the theorem is explicitly posed for a fixed finite instance (e.g., fixed $n = 4, 8, 16$) OR explicitly formulated as a **single concrete finite-dimensional counterexample**.
   - **Reject**: *"Prove Cassini's identity for all $n$."*, *"Prove Feit–Thompson for all odd orders."*

2. **Undecidable or Non-Linear Group Presentations**
   - Groups lacking a faithful finite-dimensional linear representation $\rho: G \hookrightarrow GL(d, \mathbb{R})$ (`d <= 64`) or permutation representation (`d <= 256`) cannot be embedded into Serrex's state space without collapsing distinct elements.
   - **Reject**: Higman's group, infinite Burnside groups $B(m, n)$, Boone–Novikov groups, non-associative magmas represented as associative matrices.

3. **Modular ($\mathbb{F}_p$), $p$-Adic ($\mathbb{Q}_p$), & Analytic Number Theory**
   - Serrex optimizes continuous Frobenius/Euclidean defects over $\mathbb{R}$ or finite-set compositions (`0..d-1`). It cannot prove modular congruences mod $p$, Pell/Diophantine equations, prime counting / Liouville zeta asymptotics (e.g., Pólya's conjecture), or irrationality proofs in $\mathbb{Q}_p$.
   - **Reject**: Number theory competition problems, $\mathbb{F}_p$ polynomial sums, Pólya's conjecture.

4. **Infinite-Dimensional Real Analysis & Point-Set / Algebraic Topology**
   - Function spaces ($C([0,1]), L^2$), asymptotic limits as $x \to \infty$ (e.g., $\sin(x^2)$ derivative unboundedness), uniform convergence / series rearrangements, integrals on $[0,1]^2$, homotopy types of manifolds ($L(7,1)$ vs $L(5,1)$), Noetherian/UFD ring ideals, and graph-planarity/Hamiltonicity conjectures **cannot** be faithfully reduced to finite-dimensional matrix diagonalization or Lie triangulation.
   - **Reject**: Do NOT construct "Jet space proxies" ($J^k$ truncation of non-analytic functions or small $SO(2)/C_4$ blocks) for global analysis or topology theorems.

5. **Non-Genuine High-Dimensional Padding & Strawman Proxies**
   - A benchmark labeled `dim64` or `dim16` MUST act nontrivially across its stated dimensions (no padding a $4\times 4$ block with $I_{60}$ and calling it a 64-D theorem).
   - **Inverse Note**: Non-invertible / singular / idempotent generators ARE **explicitly supported** via `algebra_type: "ALGEBRA_MONOID"` (with `NO_INVERSE = 255` in `inverse_table`) and `TRANSFORM_DISCRETE_VECTOR`. Do NOT distort a semigroup/projection problem into an artificial invertible group!

### Standard Rejection Report Template
If a candidate fails Criteria 1–5, **STOP** and emit:
```markdown
### Serrex Suitability Rejection Report
- **Problem Statement**: <exact quoted statement>
- **Violation**: Criterion <X> (<Name>)
- **Justification**: <Why Cayley search over GL(d, R) / M_d(R) / Fin_d cannot faithfully model this>
- **Finite Instance Reduction Possible?**: [Yes / No]
```

---

## 3. Complete Transform Types, Algebra Types & Exact Loss Modes

### Transform Types (`transform_type`)
| Enum String | ID | State & Action Law | Allowed Algebra |
| :--- | :---: | :--- | :--- |
| `TRANSFORM_CONJUGACY_PAIR` | 0 | Pair $(A, B) \in \mathbb{R}^{d\times d}^2$; action $(G_k A G_k^{-1},\; G_k B G_k^{-1})$ (requires invertible $G_k$) | `ALGEBRA_GROUP` |
| `TRANSFORM_LEFT_MULT` | 1 | Matrix $A \in \mathbb{R}^{d\times d}$; action $A \leftarrow G_k A$ | `ALGEBRA_GROUP` or `ALGEBRA_MONOID` |
| `TRANSFORM_DISCRETE_VECTOR` | 2 | Map $v: \{0,\dots,d-1\} \to \{0,\dots,d-1\}$; action $v[i] \leftarrow g_k[v[i]]$ (left composition) | `ALGEBRA_GROUP` or `ALGEBRA_MONOID` |

### Algebra Types (`algebra_type`)
- `ALGEBRA_GROUP` (0): Every generator `k` has a valid involutive inverse `inv = inverse_table[k]` (`inv != 255`, `inv_table[inv] == k`, `G_k @ G_{inv} == I_d` or `g_k[g_{inv}[i]] == i`).
- `ALGEBRA_MONOID` (1): Generators may be singular (`det == 0`), idempotent (`G^2 == G`), or non-bijective maps. Non-invertible actions MUST set `inverse_table[k] = 255` (`NO_INVERSE`).

### Exact Loss Modes (`loss_mode`)
Always match your mathematical objective to what **both** CUDA (`src/serrex_cuda_swarm.cu`) and `serrex.verifier` actually compute:

| Loss Mode | ID | Exact Formula (`A, B, target = target_mask, d = active_dim`) | Intended Use |
| :--- | :---: | :--- | :--- |
| `LOSS_LIE_SOLVABILITY` | 0 | $\frac{\|\operatorname{tril}(A, -1)\|_F^2 + \|\operatorname{tril}(B, -1)\|_F^2}{\text{base\_norm}}$ | Lie/Engel/Jacobson Borel upper-triangulation; tournament topological sort |
| `LOSS_SYMPLECTIC_IDENTITY` | 1 | $\frac{\|A - I_d\|_F^2}{d}$ (note: `target_mask` is **NOT** in loss; verifier enforces $M^T\Omega M=\Omega$ only when all generators $\in Sp(2n,\mathbb{R})$) | $Sp(2n,\mathbb{R})$ frame recovery to $I_d$, quantum gate reduction to $I_d$, invertible group word reduction to $I_d$ |
| `LOSS_INVARIANT_SUBSPACE` | 2 | $\frac{\|A - \text{target\_mask}\|_F^2}{d}$ | Exact Frobenius target matching normalized by $d$ |
| `LOSS_SPECTRAL_DIAGONAL` | 3 | $\frac{\|\operatorname{off\_diag}(A)\|_F^2 + \|\operatorname{off\_diag}(B)\|_F^2}{\text{base\_norm}}$ | Joint eigenbasis discovery ($[A,B]=0$) & certified spectral/Jordan/rational-field obstructions |
| `LOSS_TARGET_MATRIX` | 4 | CUDA: $\frac{\|A - T\|_F^2}{\text{base\_norm}}$, Verifier: $\frac{\|A - T\|_F^2}{d}$ ($T=\text{target\_mask}$) | Group/monoid synthesis toward explicit target matrix $T \neq I_d$ (Boolean gates, Coxeter targets) |
| `LOSS_SUBSPACE_CONTAINMENT` | 5 | $\frac{\|(I_d - P) A\|_F^2}{d}$ ($P = \text{target\_mask}$) | Driving image of $A$ into $\operatorname{Im}(P)$ (subspace containment / invariant subspace) |
| `LOSS_PAIRWISE_SYNCHRONIZING` | 6 | $\frac{d^2 - \sum_{r=0}^{d-1} c_r^2}{d(d-1)}$ ($c_r$ = multiplicity of value $r$ in state) | Černý / DFA synchronization to a constant state (`rank = 1`) |
| `LOSS_IMAGE_DEFECT` | 7 | $\frac{\max(0,\; |\operatorname{Im}(v)| - \text{target\_rank})}{\max(1,\; d - \text{target\_rank})}$ | Transformation monoid collapse to exact target image cardinality (`target_rank`) |
| `LOSS_DISCRETE_HAMMING` | 8 | $\frac{\#\{i : v[i] \neq \text{target\_vector}[i]\}}{d}$ | Permutation groups, Rubik's cube states, word matching on finite sets |

> [!CAUTION]
> **Critical Loss-Mode Gotchas**:
> 1. `LOSS_SYMPLECTIC_IDENTITY` ALWAYS measures distance to **`I_d`**, ignoring `target_mask`. Use `LOSS_TARGET_MATRIX` when the target matrix is not $I_d$.
> 2. On `TRANSFORM_CONJUGACY_PAIR`, Serrex prunes states with $\|A\|_F^2 < 10^{-4}$ — always choose non-zero `canonical_a`.
> 3. For `LOSS_SPECTRAL_DIAGONAL` refutations (`COMPLEX_SPECTRUM`, `NON_COMMUTING`, `DEFECTIVE_MATRIX`, `ALGEBRAIC_FIELD_EXTENSION`), make sure the **specific obstruction triggered** is mathematically equivalent to the stated theorem! Notice `ALGEBRAIC_FIELD_EXTENSION_OBSTRUCTION` only holds when **every** generator matrix has rational entries over $\mathbb{Q}$.

---

## 4. Representation Theory Cookbook (Exact Verified Formulas)

### Recipe 1: Sanov Free Group $F_2 \hookrightarrow SL(2, \mathbb{Z})$
$$a = \begin{pmatrix} 1 & 2 \\ 0 & 1 \end{pmatrix}, \quad a^{-1} = \begin{pmatrix} 1 & -2 \\ 0 & 1 \end{pmatrix}, \quad b = \begin{pmatrix} 1 & 0 \\ 2 & 1 \end{pmatrix}, \quad b^{-1} = \begin{pmatrix} 1 & 0 \\ -2 & 1 \end{pmatrix}.$$

### Recipe 2: Artin Braid Group $B_4 \hookrightarrow GL(8, \mathbb{R})$ (Exact Unreduced Burau Representation)
The unreduced Burau representation of $B_n$ ($n=4$) at parameter $t \in \mathbb{C}\setminus\{0, 1\}$ replaces strands $(i, i+1)$ (0-indexed `i in {0, 1, 2}`) with the $2\times 2$ complex block:
$$B_i(t) = \begin{pmatrix} 1 - t & t \\ 1 & 0 \end{pmatrix}, \qquad B_i(t)^{-1} = \begin{pmatrix} 0 & 1 \\ t^{-1} & 1 - t^{-1} \end{pmatrix}$$
inside $I_4$, and embeds $M = X + iY \in GL(4, \mathbb{C})$ into $GL(8, \mathbb{R})$ via $z = a + bi \mapsto \begin{pmatrix}a & -b \\ b & a\end{pmatrix}$ (`t = exp(i * pi / 3)` gives exact orthogonal-scaled integer-friendly $\frac{1}{2}, \frac{\sqrt{3}}{2}$ entries).
Always programmatically assert:
- $\sigma_1 \sigma_2 \sigma_1 = \sigma_2 \sigma_1 \sigma_2$,
- $\sigma_2 \sigma_3 \sigma_2 = \sigma_3 \sigma_2 \sigma_3$,
- $\sigma_1 \sigma_3 = \sigma_3 \sigma_1$.
*(Do NOT use upper-triangular transvections — they do not satisfy the braid relations! Also note Burau matrices are NOT symplectic.)*

### Recipe 3: Standard Solvable ISA (`build_solvable_isa(d, alpha=0.05)` in `compiler.py`)
Whenever using the default $SL(d)$ conjugacy ISA (`transform_type: "TRANSFORM_CONJUGACY_PAIR"` without custom generators, or when copying `build_solvable_isa(d)`), **the exact 15 generators and `generator_meanings` MUST match `src/serrex/compiler.py`**:
- `G_0`: `Identity I_d` (`inv = 0`)
- `G_1 / G_2`: `Transv_{0,1}(+1)` / `Transv_{0,1}(-1)` (`G[0,1] = +-1`, `inv = 2 / 1`)
- `G_3 / G_4`: `Transv_{1,0}(+1)` / `Transv_{1,0}(-1)` (`G[1,0] = +-1`, `inv = 4 / 3`)
- `G_5 / G_6`: `SignedSwap_{0,1}` / `SignedSwap_{0,1}^{-1}` (`(0,1)->+1, (1,0)->-1` vs `(0,1)->-1, (1,0)->+1`, `inv = 6 / 5`)
- `G_7 / G_8`: `SignedSwap_{0,d/2}` / `SignedSwap_{0,d/2}^{-1}` (`(0,d/2)->+1, (d/2,0)->-1` and inverse, `inv = 8 / 7`)
- `G_9 / G_10`: `SignedBraid^+` / `SignedBraid^-` (cyclic signed shift `k -> k+1`, `d-1 -> -e_0`, and transpose, `inv = 10 / 9`)
- `G_11 / G_12`: `Transv_{1,2}(+1)` / `Transv_{1,2}(-1)` (`G[1,2] = +-1`, `inv = 12 / 11`)
- `G_13 / G_14`: `Cartan(e^{+0.05}, e^{-0.05})` / `Cartan(e^{-0.05}, e^{+0.05})` on `(0,0),(1,1)` (`inv = 14 / 13`)

**Important for `d = 32, 48, 64` or strictly rational problems (`ALGEBRAIC_FIELD_EXTENSION_OBSTRUCTION`)**:
- For strictly rational $GL(d, \mathbb{Q})$ problems, **do NOT include `e^{\pm 0.05}`** in `G_13/G_14` (replace with rational $D(2, 1/2)$ or an additional rational transvection/swap).
- For `d = 64` constructive problems, a sparse local ISA with only 1 transvection pair + 1 shift takes too many steps to reach coordinates far from `0`; instead define multi-block generators (or up to `MAX_GENS = 64` coordinate shears/swaps) coupling all blocks of `d = 64`.

### Recipe 4: Standard Symplectic ISA (`build_symplectic_isa(d, alpha=0.05)` in `compiler.py`)
With $\Omega = \begin{pmatrix}0 & I_n \\ -I_n & 0\end{pmatrix}$ ($d = 2n$), **the exact 15 generators from `src/serrex/compiler.py` are**:
- `G_0`: `Identity I_d` (`inv = 0`)
- `G_1 / G_2`: `Coordinate Transvection T_{q0, q1}(+-1)` (`(0,1)+=1, (n+1,n)-=1` and inverse)
- `G_3 / G_4`: `Coordinate Transvection T_{q1, q0}(+-1)` (`(1,0)+=1, (n,n+1)-=1` and inverse)
- `G_5 / G_6`: `Momentum Kick K_0(+-1)` (`(n,0) +-= 1`)
- `G_7 / G_8`: `Position Shear S_0(+-1)` (`(0,n) +-= 1`)
- `G_9 / G_10`: `Symplectic Quarter-Turn J_0 / J_0^{-1}` in `(q_0, p_0)` (`(n,0)->+-1, (0,n)->-+1`)
- `G_11 / G_12`: `Cross-Mode Squeezing Transvection S_{0,1}(+-1)` (`(0,n+1)+-=1, (1,n)+-=1`)
- `G_13 / G_14`: `Symplectic Cartan Scaling D_0(e^{+-0.05})` (`(0,0)=e^{+-a}, (n,n)=e^{-+a}`)

### Recipe 5: Quantum Unitary Synthesis in $SU(2^q) \hookrightarrow SO(2^{q+1})$
Embed $U = X + iY \in SU(N)$ ($N = 2^q$) into $SO(2N)$ via $\rho(U) = \begin{pmatrix}X & -Y \\ Y & X\end{pmatrix}$.
- Always verify complex determinant $\det_{\mathbb{C}}(U) = +1.0$! (For odd-parity gates like `CNOT`, `SWAP`, `CSWAP`/`Fredkin`, or `CCNOT`/`Toffoli` which have $\det_{\mathbb{C}} = -1$, multiply by the $N$-th root of $-1$, e.g. $e^{i\pi/4}$ for $N=4$ and $e^{i\pi/8}$ for $N=8$, so $\det_{\mathbb{C}}(e^{i\pi/N} U) = +1$!)
- For mixed discrete-skeleton + continuous-Euler specs (`discrete_skeleton_opcodes`), verify that 2-qubit entangling gates (e.g. `CNOT`, `ISWAP`) are listed in `discrete_skeleton_opcodes` while 1-qubit Euler rotations (`RX`, `RY`, `RZ`) are outside it and form non-commuting $SU(2)$ axes on each qubit.

### Recipe 6: Automata, Monoids & Geometric Puzzles (`TRANSFORM_DISCRETE_VECTOR`)
- **Synchronizing DFA (`LOSS_PAIRWISE_SYNCHRONIZING`)**: Start with `canonical_vector = [0, 1, ..., d-1]`; supply transition maps `generator_vectors[k]` (`0 <= v[i] < d`) and set `algebra_type: "ALGEBRA_MONOID"` and `inverse_table[k] = 255` for non-bijective maps. Note that `MAX_GENS = 64`, so unused identity padding slots are NOT required (even `K=3` works on GPU; keep `K=15` only if 18,496-byte fixed C ABI `.bin` serialization is needed).
- **Transformation Monoid Image Collapse (`LOSS_IMAGE_DEFECT`)**: Set `target_rank = r` and supply idempotent/collapsing generators in `generator_vectors` or matrix `generators`.
- **Geometric Puzzles (`rubik_slice_48`, `rubik_2x2x2`, etc.)**: **NEVER hand-type facelet index permutations.** Always compute permutations from an explicit 3D `(x, y, z, nx, ny, nz)` coordinate + normal model under exact $90^\circ$ rotation matrices, then programmatically assert move orders (order 4), commutator orders (e.g., `[U, R]` order 6 on $3\times 3\times 3$), distinctness of all non-identity generators, exact orbit partitions (`21 + 18 + 9 = 48` on $\langle U, R, F \rangle$), and exact inverse compositions.

---

## 5. Mandatory Verification Protocol Before Accepting Any Spec

Every generated or modified `problems/*.json` MUST be created via a Python script (`float64`) and pass **all 6 checks** before acceptance:

1. **Citation & Theorem Accuracy**: If citing a theorem or competition (Putnam, IMC, IMO), verify the exact statement against authoritative competition archives/literature.
2. **Hypothesis Verification (`residual < 1e-10`)**: Numerically verify in `np.float64` that `canonical_a`, `canonical_b`, `target_mask`, and `generators` satisfy every stated hypothesis (e.g., $A^2 B + B A^2 = 2ABA$, $[A,[A,B]]=0$, $S^T\Omega S=\Omega$, $P^2=P=P^T$, braid relations, or $e^{i\pi/8}\text{CSWAP}\in SU(8)$).
3. **Full Dimension Utilization**: Verify no trivial $I_{d-k}$ padding is used to fake high-dimensional difficulty (`nontrivial_dim_count == active_dim` on all new/fixed benchmarks; every `dim=64` spec acts across all 64 dimensions).
4. **Algebraic & Inverse Consistency**:
   - `generators[k]` / `generator_vectors[k]` match `semantic_dictionary.generator_meanings[f"G_{k}"]`.
   - `inverse_table` is involutive and exact (`G_k @ G_{inv} == I_d` or `255` only in `ALGEBRA_MONOID`).
   - Initial loss is non-trivial ($\text{loss}_0 > 10^{-3}$ unless explicitly testing identity).
5. **Goal / Obstruction Equivalence**: Confirm `loss < 1e-4` (or the triggered `verifier.py` obstruction) is mathematically equivalent to the stated conclusion (no strawman defects).
6. **End-to-End Execution**: Run `uv run --no-sync serrex compile problems/<name>.json` (when `dim <= 16`) and `uv run --no-sync serrex solve problems/<name>.json` to verify the expected verdict (`SOLVED`, `REFUTATION_CERTIFIED`, or documented open synthesis gap).

---

## 6. CLI Workflow & Artifact Hygiene

```bash
# 1. One-shot GPU solve & double-precision certificate verification:
uv run serrex solve problems/<problem_name>.json

# 2. Standalone compilation to build/problems/*.bin & build/gen/*.c (for dim <= 16):
uv run serrex compile problems/<problem_name>.json

# 3. Full suite integrity & CUDA tests:
make lint && make test
```

> [!IMPORTANT]
> Never use bare `python` or commit generated artifacts (`.bin`, `.c`, `_certificate.json`). Generated build outputs belong strictly under `build/`.
