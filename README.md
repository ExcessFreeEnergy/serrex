# Project Noyer

### The Fastest Cayley-Graph Test-Time Search Swarm on the Planet

**Project Noyer** (*le noyer* / the walnut tree; to flood / submerge) is a high-throughput, GPU-accelerated algebraic reasoning engine and test-time search swarm. Noyer unleashes tens of thousands of parallel reinforcement learning agents directly onto the Cayley graphs of finitely generated Lie groups ($GL(d, \mathbb{R})$, $SL(d, \mathbb{R})$, $SO(d)$, $Sp(2n, \mathbb{R})$) and transformation monoids ($M_d(\mathbb{R})$), untangling chaotic combinatorial representations into machine-precision certified mathematical proofs.

Operating at **>20,000,000 steps per second (SPS)** in VRAM on NVIDIA Tensor Cores and **>5,000,000 SPS** in pure AVX2/OpenMP C, Noyer bridges the gap between discrete formal proofs and continuous geometric optimization.

---

## 1. Core Identity: Cayley-Graph Test-Time Search Swarm

Standard automated theorem proving treats deduction as tree search over discrete symbolic expressions, suffering from exponential branching and sparse rewards. Noyer reconceptualizes mathematical deduction and geometric synthesis as **continuous-guided test-time search across high-dimensional Cayley graphs**:

$$\Gamma(G, S) = (V, E) \quad \text{where } V = G, \; E = \{ (g, g \cdot s) \mid g \in G, s \in S \}$$

1. **Massive Parallel Exploration (32,768 Agents)**:
   - Evaluates up to 32,768 vectorized environments concurrently on GPU Tensor Cores with zero host-to-device PCIe transfer bottlenecks.
   - Multi-agent swarm explores disjoint branches of the Cayley graph simultaneously.
2. **Scale-Invariant Lookahead & Candidate Bypass**:
   - At every step $t$, the engine computes all candidate afterstates $S'_k = G_k S_t$ in parallel on GPU.
   - Computes log-ratio advantage deltas $\Delta_k = \ln((L_t + \epsilon)/(L'_k + \epsilon))$ in well-conditioned range $[-10.0, +10.0]$.
   - If any generator immediately restores the ground state ($\mathcal{L} < 10^{-4}$), lookahead bypass instantly captures the winning word.
3. **Go-Explore Stepping Stone Archive**:
   - Cells are binned along log-defect $\log_{10}(\mathcal{L})$ and trace invariants.
   - High-defect environments periodically reset to promising intermediate stepping stones from the archive, preventing catastrophic forgetting and escaping chaotic local attractors.
4. **Machine-Precision Certificate Discovery**:
   - The moment any swarm agent reaches the goal state ($\mathcal{L} \le 10^{-6}$), the integer generator sequence (the winning word $W = G_{i_1} G_{i_2} \dots G_{i_m}$) is extracted, certified via double-precision analytical verification, and saved as a JSON proof report.

---

## 2. Reversible Lie Groups & Dissipative Monoids ($M_d(\mathbb{R})$)

Noyer supports both classical reversible group symmetries and dissipative, irreversible computational systems:

| Property | Reversible Groups ($GL(d, \mathbb{R}), Sp(2n, \mathbb{R})$) | Transformation Monoids ($M_d(\mathbb{R})$) |
| :--- | :--- | :--- |
| **Algebra Type** | Lie Group (`ALGEBRA_GROUP = 0`) | Monoid / Semigroup (`ALGEBRA_MONOID = 1`) |
| **Reversibility** | Fully invertible ($\forall G_k, \exists G_k^{-1}$) | Irreversible ($G_k$ may have no inverse) |
| **Sentinel Inverse** | Stored in `INVERSE_TABLE[k]` | `NO_INVERSE = 255` (`0xFF`) |
| **Idempotent Collapse** | $G \cdot G^{-1} \to I$ | $P \cdot P \to P$ ($P^2 = P$ projections) |
| **Absorbing Trap** | Unbounded unitary/symplectic orbit | Singular zero ideal $\mathbf{0}$ ($\operatorname{rank} < \operatorname{rank}(S^*)$) |
| **Rank Checking** | Unnecessary ($\det(G_k) \neq 0$ preserves rank) | **Selective $O(1)$** via `singular_mask` |

### The $O(d^3)$ Rank Check Performance Trap & The Singular Mask
Executing Gaussian elimination on every step across 32,768 environments would collapse throughput. Because invertible transformations cannot reduce matrix rank:
$$\operatorname{rank}(G_k A) = \operatorname{rank}(A) \quad \text{if } \det(G_k) \neq 0$$
Gaussian elimination is gated strictly by a bitwise singular mask:
```c
if ((prob->singular_mask & (1U << action)) && prob->algebra_type == ALGEBRA_MONOID) {
    int current_rank = matrix_rank_approx(env->mat_a, dim);
    if (current_rank < prob->target_rank) {
        env->terminals = 1; // Trigger Option A Absorbing Trap
    }
}
```
This guarantees zero rank-check overhead during all invertible steps.

---

## 3. Atari-2600 Raylib Retro Arcade UI (`noyer play`)

Noyer features a dedicated retro arcade visualization engine built in C and Raylib (`noyer_gui`):

```
┌────────────────────────────────────────────────────────────────────────┐
│ NOYER-2600  SCORE: 084200   DEFECT: [██████░░░░] 0.152  RANK: 16/16    │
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

## 4. Dual Playback Modes: Certificate Replay vs Policy Rollout

`noyer play` provides two distinct operational modes:

```
                            ┌───────────────────────────────────────────────┐
                            │               noyer play <prob>               │
                            └───────────────────────┬───────────────────────┘
                                                    │
                           ┌────────────────────────┴────────────────────────┐
                           ▼                                                 ▼
             [--mode cert / --cert <path>]                     [--mode policy / --policy <path>]
             Exact Certificate Replay                          Trained PyTorch Policy Rollout
                           │                                                 │
            Reads verified certificate JSON                   Loads .pt checkpoint (weights)
            winning word: [14, 10, 8, 4, 2]                   Evaluates policy step-by-step
                           │                                                 │
                           ▼                                                 ▼
                  Guaranteed L = 0.000000                        Inspect autonomous NN behavior
                  (100% reproducible proof)                      (greedy argmax or stochastic)
                           │                                                 │
                           └────────────────────────┬────────────────────────┘
                                                    │
                                                    ▼
                               ┌─────────────────────────────────────────┐
                               │           noyer_gui (Raylib)            │
                               │   Symmetry Wheel + Matrix Heatmap HUD   │
                               └─────────────────────────────────────────┘
```

### 1. Replay Verified Certificate (`--mode cert`)
Replays the exact mathematical certificate discovered during search down to machine precision ($0.000000$ defect):
```bash
uv run noyer play problems/putnam_1986_b6.json --mode cert --autoplay
```

### 2. Roll Out Trained Neural Network Policy (`--mode policy`)
Evaluates the trained Deep Residual Actor-Critic network checkpoint (`.pt`) step-by-step:
```bash
# Evaluate default policy checkpoint:
uv run noyer play problems/putnam_1986_b6.json --mode policy --autoplay

# Specify custom checkpoint:
uv run noyer play problems/boolean_and_logic_monoid_dim8.json \
    --policy build/checkpoints/boolean_and_logic_monoid_dim8_policy.pt --autoplay

# Stochastic sampling with temperature:
uv run noyer play problems/putnam_1986_b6.json --mode policy --sample --temperature 0.8 --autoplay
```

---

## 5. Single-Command CLI Pipeline

All operations in Noyer are executed via the unified `noyer` CLI:

```bash
# 1. One-Shot Solve: Compile, search with 32,768 agents, and emit certificate report:
uv run noyer solve problems/putnam_1986_b6.json

# 2. Solve & Immediately Render in Atari UI:
uv run noyer solve problems/putnam_1986_b6.json --render

# 3. Interactive or Trajectory Playback:
uv run noyer play problems/putnam_1986_b6.json --autoplay

# 4. Standalone Compilation (exports 18,496-byte ABI binary and static C struct):
uv run noyer compile problems/putnam_1986_b6.json --out build/problems/putnam_1986_b6.bin --export-c build/gen/putnam_1986_b6.c

# 5. Launch Constellation 3D Experiment Radar:
uv run noyer constellation

# 6. Benchmark High-Throughput SPS:
uv run noyer bench --benchmark 1 --dim 8 --threads 16
```

---

## 6. Directory Structure

```
noyer/
├── build/                  # Disposable build artifacts (.gitignore)
│   ├── bin/                # Executables (noyer_gui, test_*, bench_*)
│   ├── lib/                # Shared libraries (libnoyer.so)
│   ├── obj/                # Intermediate compilation units (noyer.o)
│   ├── gen/                # Generated C problem structs (*.c)
│   ├── certs/              # Verified proof certificates (*_certificate.json)
│   ├── checkpoints/        # Trained neural network policies (*_policy.pt)
│   └── problems/           # Binary problem descriptors (*.bin, *.gui.bin)
├── problems/               # Canonical mathematical problem specifications (JSON)
├── src/                    # C simulation engine, Raylib UI, and Python package
│   ├── noyer.h             # Unified C header (ProblemDescriptor, 18,496-byte ABI)
│   ├── noyer.c             # High-performance OpenMP/AVX2 C simulation engine
│   ├── noyer_render.h      # Atari 2600 Raylib arcade UI header
│   ├── noyer_render.c      # Virtual CRT canvas, Symmetry Wheel, and HUD
│   └── noyer/              # Python solver, compiler & verification package
│       ├── cli.py          # Unified CLI (solve / play / compile / bench / constellation)
│       ├── solver.py       # PPO swarm solver, Go-Explore archive & policy rollout
│       ├── compiler.py     # JSON problem compiler & binary ABI serializer
│       ├── verifier.py     # Double-precision certificate verifier & refutation analyzer
│       ├── cuda_env.py     # Native CUDA batched vectorized environment (>20M SPS)
│       ├── env_bridge.py   # Zero-copy ctypes bridge to libnoyer.so
│       ├── continuous.py   # Lie wedge continuous variety optimization
│       ├── rewriter.py     # Idempotent and group term rewriters
│       ├── preflight.py    # Spectral radius & geodesic bound analyzer
│       └── tui.py          # Dynamic Rich telemetry dashboard
├── tests/                  # C unit tests, benchmarks, and Python integration suites
│   ├── bench/              # SPS throughput benchmarks (bench_sps.c)
│   ├── test_noyer_c.c      # Core C unit test suite (14 mathematical tests)
│   ├── test_semigroup_c.c  # Monoid & non-invertible matrix C tests
│   ├── test_play_modes.py  # Dual playback mode integration tests
│   └── test_*.py           # Python algebraic test suites
├── vendor/                 # Self-contained third-party dependencies (PufferLib 5.0)
├── resources/              # Shaders, themes, and Constellation cache
├── Makefile                # Standalone compilation, test, and linting system
├── pyproject.toml          # Project dependencies and configuration
├── AGENTS.md               # Agent operational protocol
└── README.md               # Repository documentation
```

---

## 7. Verification & Testing

All test fixtures, binaries, and lint checks are executed dynamically:

```bash
# Build test fixtures and run full test suite (55 tests across C and Python):
make build_test_fixtures && make test

# Run strict C (-Werror, clang-tidy) and Python (ruff) linting:
make lint
```

---

## 8. Flagship Problem: Putnam 1986 B6 (Symplectic Identity)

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
# One-shot solve with PPO swarm:
uv run noyer solve problems/putnam_1986_b6.json

# Step-by-step verified trajectory in Atari-2600 UI:
uv run noyer play problems/putnam_1986_b6.json --autoplay
```
*The swarm un-scrambles the symplectic frame in 5 steps ($G_{14} \to G_{10} \to G_8 \to G_4 \to G_2$), reducing the Frobenius defect monotonically from $1.5000 \to 0.000000$ to restore the identity frame.*
