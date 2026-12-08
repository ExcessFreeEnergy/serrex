# Serrex Problem Compiler & Mathematical Translation Reference

This document is the root-level quick reference for translating finite-dimensional mathematical problems into Serrex JSON specs (`problems/*.json`), binary `ProblemDescriptor` artifacts (`build/problems/*.bin`), and verifiable proof certificates.

For the full representation cookbook, exact loss/ISA tables, and the 6-point numerical verification gate, see [.agents/skills/serrex-problem-compiler/SKILL.md](file:///home/gauss/code/serrex/.agents/skills/serrex-problem-compiler/SKILL.md).

---

## 1. Operational Paradigm & Engine Scope

Serrex is a **finite-dimensional Cayley-graph / digraph GPU swarm solver**:
1. **Matrices (`2 <= active_dim <= 64`)**: Warp-cooperative kernels (`d in {8, 16}`) and batched cuBLAS (`d <= 64`) over `TRANSFORM_CONJUGACY_PAIR` ($G A G^{-1}, G B G^{-1}$) and `TRANSFORM_LEFT_MULT` ($G A$), supporting both `ALGEBRA_GROUP` and `ALGEBRA_MONOID` (`NO_INVERSE = 255`), with up to `MAX_GENS = 64` generators on GPU (`15` for the fixed 18,496-byte C ABI `.bin`).
2. **Discrete Vectors (`2 <= active_dim <= 256`)**: Warp-cooperative transition/permutation composition (`TRANSFORM_DISCRETE_VECTOR`) for synchronizing automata, transformation monoids, permutation groups, and geometric puzzles (Rubik's cubes).
3. **Rigorous 3-Verdict Verification (`serrex.verifier`)**:
   - `SOLVED`: Double-precision (`float64`) replay reaches defect `< 1e-4`.
   - `REFUTATION_CERTIFIED`: Analytic invariant obstruction (complex Schur spectrum, non-commuting `[A, B] != 0`, defective Jordan blocks, non-nilpotent `[A, B]`, rational field extension under strictly $GL(d,\mathbb{Q})$ generators, or $\det/\Omega$ violation under $\det=1$/$Sp(2n)$ generators).
   - `UNRESOLVED`: Stalled without analytical impossibility proof.

---

## 2. Mathematical Feasibility Gate (Required Before Compilation)

Reject any candidate proposition that fails **any** of these 5 gates (never build small-block $I_{d-k}$ proxies or refutation-hook decoys):
1. **Universal $\forall n$ Induction**: Reject unless evaluated at a fixed dimension (`d <= 64` / `256`) or explicitly framed as a concrete counterexample.
2. **Non-Linear / Undecidable Groups**: Reject finitely presented groups without faithful finite-dimensional linear (`d <= 64`) or permutation (`d <= 256`) representations.
3. **Modular ($\mathbb{F}_p$), $p$-Adic ($\mathbb{Q}_p$), & Analytic Number Theory**: Reject discrete congruences and prime/zeta asymptotics.
4. **Infinite-Dimensional Analysis, Topology & Global Graph Conjectures**: Reject problems whose truth depends on limits at $\infty$, $C([0,1])$, manifolds/homotopy, UFD/Noetherian ideals, or planarity/Hamiltonicity — never wrap them in bogus finite-matrix proxies.
5. **High-Dimensional Integrity**: Any `dim64` / `dim32` / `dim16` benchmark must act nontrivially across its claimed dimensions; singular/idempotent operators belong in `ALGEBRA_MONOID` (`inverse_table[k] = 255`), not contorted into invertible matrices.

---

## 3. Supported Loss Modes

| Loss Mode | Exact Formula | Domain |
| :--- | :--- | :--- |
| `LOSS_LIE_SOLVABILITY` (0) | $(\|\operatorname{tril}(A, -1)\|_F^2 + \|\operatorname{tril}(B, -1)\|_F^2) / \text{base\_norm}$ | Lie/Engel Borel triangulation, topological tournament sort |
| `LOSS_SYMPLECTIC_IDENTITY` (1) | $\|A - I_d\|_F^2 / d$ | $Sp(2n)$ frame recovery, $SU(2^q)$ gate synthesis, group word reduction to $I_d$ |
| `LOSS_INVARIANT_SUBSPACE` (2) | $\|A - \text{target\_mask}\|_F^2 / d$ | Target matrix matching normalized by $d$ |
| `LOSS_SPECTRAL_DIAGONAL` (3) | $(\|\operatorname{off\_diag}(A)\|_F^2 + \|\operatorname{off\_diag}(B)\|_F^2) / \text{base\_norm}$ | Simultaneous diagonalization & spectral/Jordan/field obstructions |
| `LOSS_TARGET_MATRIX` (4) | $\|A - \text{target\_mask}\|_F^2 / \text{base\_norm}$ (verifier: $/ d$) | Arbitrary target synthesis ($T \neq I_d$) in groups or monoids |
| `LOSS_SUBSPACE_CONTAINMENT` (5) | $\|(I_d - \text{target\_mask}) A\|_F^2 / d$ | Subspace containment into projector image $\operatorname{Im}(P)$ |
| `LOSS_PAIRWISE_SYNCHRONIZING` (6) | $(d^2 - \sum_r c_r^2) / (d(d-1))$ | Synchronizing DFA rank-1 reset word discovery |
| `LOSS_IMAGE_DEFECT` (7) | $\max(0, |\operatorname{Im}(v)| - \text{target\_rank}) / \max(1, d - \text{target\_rank})$ | Transformation monoid image collapse to exact rank |
| `LOSS_DISCRETE_HAMMING` (8) | $\#\{i : v[i] \neq \text{target\_vector}[i]\} / d$ | Permutations & geometric puzzle word search |

---

## 4. CLI Workflow

```bash
uv run serrex solve problems/<problem_name>.json
uv run serrex compile problems/<problem_name>.json
make lint && make test
```
