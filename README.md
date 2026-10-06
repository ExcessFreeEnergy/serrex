# Project Serrex

### The Fastest Cayley-Graph Test-Time Search Swarm on the Planet

**Project Serrex** (*le serrex* / the walnut tree; to flood / submerge) is a high-throughput, GPU-accelerated algebraic reasoning engine and test-time search swarm. Serrex unleashes massive parallel search swarms directly onto the Cayley graphs of finitely generated Lie groups ($GL(d, \mathbb{R})$, $SL(d, \mathbb{R})$, $SO(d)$, $Sp(2n, \mathbb{R})$) and transformation monoids ($M_d(\mathbb{R})$), untangling chaotic combinatorial representations into machine-precision certified mathematical proofs.

Operating at **>2,750,000,000 branching expansions per second (>2,750 MNPS)** on NVIDIA Tensor Cores with **< 500 MB GPU VRAM**, Serrex transforms formal automated deduction from slow sequential tree search into pure, high-throughput algebraic hardware execution.

---

## 1. Core Identity: Cayley-Graph Test-Time Search Swarm

Standard automated theorem proving treats deduction as tree search over discrete symbolic expressions, suffering from exponential branching and sparse rewards. Serrex reconceptualizes mathematical deduction and geometric synthesis as **continuous-guided test-time search across high-dimensional Cayley graphs and digraphs**:

$$\Gamma(G, S) = (V, E) \quad \text{where } V = G, \; E = \{ (g, g \cdot s) \mid g \in G, s \in S \}$$

1. **Massive Batched Tensor Core GEMM Branching**:
   - Expands beam frontiers ($B \times d \times d$) across all $K$ generators simultaneously using batched tensor contractions ($B \cdot K \times d \times d$).
   - Yields throughput of **>2.75 Billion expansions/second** on an RTX 4090 with zero host-to-device PCIe roundtrips.
2. **Discretized Random Projection Hashing (Commuting Path Invariance)**:
   - Deduplicates commuting paths ($[G_a, G_b] = 0$) and transposition loops despite FP32 floating-point roundoff drift:
     $$z(S) = \left\lfloor \frac{R \cdot \operatorname{vec}(S)}{\delta} \right\rceil \pmod{2^{64}}$$
   - Projects matrix state onto $m=16$ random Gaussian vectors with bucket scale $\delta = 10^{-3}$, mixed via 64-bit prime weights. States that differ only by machine epsilon map to identical hash keys.
3. **Host-Offloaded Backtracking (< 500 MB VRAM)**:
   - GPU VRAM holds strictly the active frontier ($B \times d \times d$) and candidate batch ($B \cdot K \times d \times d$).
   - For every depth level $t$, offloads only two compact 1D integer tensors to Host CPU RAM:
     - `parent_indices`: `int32` array of shape $(B,)$
     - `actions_taken`: `uint8` array of shape $(B,)$
   - Backtracking executes in $O(k)$ time on host memory when $\mathcal{L} \le 10^{-6}$ is reached, consuming $< 5.2\text{ MB}$ total across 64 depth levels.
4. **Go-Explore Stepping Stone Archive**:
   - Maintains an invariant milestone archive binned by tuple $(\lfloor \log_{10}(\mathcal{L}) \rfloor, \operatorname{round}(\operatorname{Tr}(S)), \operatorname{rank}(S))$.
   - Upon stagnation ($\ge 3$ depths with $< 1\%$ loss improvement), reseeds 20% of the active beam from diverse stepping-stone states to break out of local attractors.
5. **Machine-Precision Double-Precision Certificate Verification**:
   - The moment any swarm agent reaches the goal state ($\mathcal{L} \le 10^{-6}$), the integer generator sequence (the winning word $W = G_{i_1} G_{i_2} \dots G_{i_m}$) is extracted, certified via double-precision analytical verification, and saved as a JSON proof report.

---

## 2. Reversible Lie Groups & Dissipative Monoids ($M_d(\mathbb{R})$)

Serrex supports both classical reversible group symmetries and dissipative, irreversible computational systems:

| Property | Reversible Groups ($GL(d, \mathbb{R}), Sp(2n, \mathbb{R})$) | Transformation Monoids ($M_d(\mathbb{R})$) |
| :--- | :--- | :--- |
| **Algebra Type** | Lie Group (`ALGEBRA_GROUP = 0`) | Monoid / Semigroup (`ALGEBRA_MONOID = 1`) |
| **Reversibility** | Fully invertible ($\forall G_k, \exists G_k^{-1}$) | Irreversible ($G_k$ may have no inverse) |
| **Sentinel Inverse** | Stored in `INVERSE_TABLE[k]` | `NO_INVERSE = 255` (`0xFF`) |
| **Idempotent Collapse** | $G \cdot G^{-1} \to I$ | $P \cdot P \to P$ ($P^2 = P$ projections) |
| **Absorbing Trap** | Unbounded unitary/symplectic orbit | Singular zero ideal $\mathbf{0}$ ($\operatorname{rank} < \operatorname{rank}(S^*)$) |
| **Rank Checking** | Unnecessary ($\det(G_k) \neq 0$ preserves rank) | **Selective $O(1)$** via `singular_mask` |

### The $O(d^3)$ Rank Check Performance Trap & The Singular Mask
Because invertible transformations cannot reduce matrix rank:
$$\operatorname{rank}(G_k A) = \operatorname{rank}(A) \quad \text{if } \det(G_k) \neq 0$$
Rank collapse can only occur when applying a singular generator ($\det(G_k) = 0$). Serrex masks rank checks strictly to singular opcodes, eliminating overhead during invertible search.

---

## 3. Atari-2600 Raylib Retro Arcade UI (`serrex play`)

Serrex features a dedicated retro arcade visualization engine built in C and Raylib (`serrex_gui`):

```
┌────────────────────────────────────────────────────────────────────────┐
│ SERREX-2600  SCORE: 084200   DEFECT: [██████░░░░] 0.152  RANK: 16/16    │
├───────────────────────────────────┬────────────────────────────────────┤
│                                   │                                    │
│        THE SYMMETRY WHEEL         │       ALGEBRAIC DENSITY HUD        │
│       (Direct Graph Renderer)     │       (Matrix Heatmap S_ij)        │
│                                   │                                    │
│        (•)     (•)     (•)        │       [+][+][-][0][0][+][-][0]     │
│     (•)     (•)     (•)     (•)   │       [0][+][+][-][0][0][+][-]     │
│        (•)     (•)     (•)        │       [-][0][+][+][-][0][0][+]     │
│                                   │                                    │
├───────────────────────────────────┴────────────────────────────────────┤
│ LAST ACTION: G2 (OK)   [G1] [G2] [G3] [G4(TRAP)]   TAPE: G1 G2 G1      │
└────────────────────────────────────────────────────────────────────────┘
```

- **Phosphor Display**: Rendered onto an off-screen $640 \times 480$ CRT framebuffer with integer scaling, phosphor glow palettes (cyan, magenta, amber, neon green), and scanlines.
- **The Symmetry Wheel**: Procedural node layout (single ring for $d \le 12$, dual concentric rings for $12 < d \le 32$, and tripartite concentric 48D Rubik wheel). Nodes interpolate along circular arcs:
  $$\theta(\xi) = (1 - \xi)\theta_{\text{start}} + \xi \theta_{\text{end}}$$
- **Algebraic Density HUD**: Matrix heatmap $S_{ij}$ with Lie algebra matrix exponential geodesic interpolation:
  $$S(\xi) = \exp(\xi A_k) \cdot S_{\text{prev}} \quad \text{where } A_k = \log(G_k) \in \mathfrak{so}(d)$$
  preserving $\det(S(\xi)) \neq 0$ and manifold geometry during transitions without visual dimming.
- **Interactive Controls**:
  - `[SPACE]`: Advance one step in trajectory.
  - `[A]`: Toggle Autoplay (loops automatically from start).
  - `[R]`: Rewind to initial ground state.
  - `[LEFT] / [RIGHT]`: Seek backward/forward along tape.
  - `[1] - [9], [0]`: Manually trigger generator actions $G_1 \dots G_{10}$.

---

## 4. Single-Command CLI Pipeline

All operations in Serrex are executed via the unified `serrex` CLI:

```bash
# 1. One-Shot Solve: Compile, search with Cayley swarm, and emit certificate report:
uv run serrex solve problems/putnam_1986_b6.json

# 2. Solve & Immediately Render in Atari UI:
uv run serrex solve problems/putnam_1986_b6.json --render

# 3. Interactive or Trajectory Playback:
uv run serrex play problems/putnam_1986_b6.json --autoplay

# 4. High-Throughput Tensor Core Expansion Benchmark:
uv run serrex bench --dim 8 --generators 38 --beam-width 16384 --steps 50

# 5. Standalone Compilation (exports 18,496-byte ABI binary and static C struct):
uv run serrex compile problems/putnam_1986_b6.json --out build/problems/putnam_1986_b6.bin --export-c build/gen/putnam_1986_b6.c
```

---

## 5. Directory Structure

```
serrex/
├── build/                  # Disposable build artifacts (.gitignore)
│   ├── bin/                # Executables (serrex_gui)
│   ├── gen/                # Generated C problem structs (*.c)
│   ├── certs/              # Verified proof certificates (*_certificate.json)
│   └── problems/           # Binary problem descriptors (*.bin, *.gui.bin)
├── problems/               # Canonical mathematical problem specifications (JSON)
├── src/                    # C arcade GUI and Python search package
│   ├── serrex.h             # Lightweight C ABI header (ProblemDescriptor)
│   ├── serrex_render.h      # Atari 2600 Raylib arcade UI header
│   ├── serrex_render.c      # Virtual CRT canvas, Symmetry Wheel, and HUD
│   └── serrex/              # Python search swarm & verification package
│       ├── cayley_search.py # High-speed CUDA Cayley search swarm engine
│       ├── solver.py       # One-shot instance solver & TRS reduction
│       ├── cli.py          # Unified CLI (solve / play / compile / bench)
│       ├── compiler.py     # JSON problem compiler & binary ABI serializer
│       ├── verifier.py     # Double-precision certificate verifier
│       ├── cuda_env.py     # High-throughput CUDA vectorized environment
│       ├── continuous.py   # Lie wedge continuous variety optimization
│       ├── rewriter.py     # Idempotent and group term rewriters
│       └── preflight.py    # Spectral radius & geodesic bound analyzer
├── tests/                  # Verification and benchmark test suites
│   ├── test_cayley_search.py            # Cayley search swarm unit tests
│   ├── test_high_throughput_16k.py      # 16k vectorized environments SPS test
│   ├── test_semigroup_monoid_support.py # Monoids & non-invertible matrix tests
│   └── test_*.py                        # Algebraic test suites
├── vendor/                 # Self-contained dependencies
│   └── raylib/             # Static Raylib 5.5 for Atari UI
├── Makefile                # Standalone compilation, test, and linting system
├── pyproject.toml          # Project dependencies and configuration
├── AGENTS.md               # Agent operational protocol
└── README.md               # Repository documentation
```

---

## 6. Verification & Testing

All test fixtures, binaries, and lint checks are executed dynamically:

```bash
# Run full test suite (57 tests):
make test

# Run strict C (-Werror) and Python (ruff) linting:
make lint
```

---

## 7. Flagship Problem: Putnam 1986 B6 (Symplectic Identity)

Let $A, B, C, D \in M_n(F)$ such that:
1. $A B^T = B A^T$ (symmetric)
2. $C D^T = D C^T$ (symmetric)
3. $A D^T - B C^T = I_n$

Prove that:
$$A^T D - C^T B = I_n$$

### Symplectic Lie Group Formulation
The conditions define a block matrix $M \in \mathbb{R}^{2n \times 2n}$ in the symplectic group $Sp(2n, \mathbb{R})$:
$$M = \begin{pmatrix} A & B \\ C & D \end{pmatrix}, \quad \Omega = \begin{pmatrix} 0 & I_n \\ -I_n & 0 \end{pmatrix}, \quad M \Omega M^T = \Omega$$
Because $M \in Sp(2n, \mathbb{R})$, $M^{-1} = -\Omega M^T \Omega$, implying $M^T \Omega M = \Omega$. Expanding the $(1, 2)$ block directly yields $A^T D - C^T B = I_n$.

### Verification & Visualization
```bash
# One-shot solve with Cayley search swarm:
uv run serrex solve problems/putnam_1986_b6.json

# Step-by-step verified trajectory in Atari-2600 UI:
uv run serrex play problems/putnam_1986_b6.json --autoplay
```
*The swarm un-scrambles the symplectic frame in 5 steps ($G_{14} \to G_{10} \to G_2 \to G_4 \to G_8$), reducing the Frobenius defect monotonically from $1.5000 \to 0.000000$ to restore the identity frame.*
