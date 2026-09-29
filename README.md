# Project Noyer

**Project Noyer** (*le noyer* / the walnut tree; to flood / submerge) is a high-throughput, pure-C PufferLib 5.0 reinforcement learning environment designed to navigate abstract categorical and Lie group matrix representations using **Homotopy-Guided Optimization (Continuous Deformation)**.

Noyer bridges the sparse reward problem in chaotic algebraic spaces without violating Lie group geometry through **The Unified Algebraic Un-Scrambling Paradigm**:
- **Benchmark 1 (Default)**: Lie's Theorem Real Triangularization ($d = 8$): starts at scrambled solvable Lie algebra pair $(A, B) = M (A_0, B_0) M^{-1}$ with $[B, A] = A$; navigates simultaneous conjugacy back to upper-triangular solvable Borel form.
- **Benchmark 2 (Flagship)**: $16 \times 16$ Symplectic Invariant Recovery ($Sp(16, \mathbb{R})$): starts at scrambled symplectic state $S = M \in Sp(16, \mathbb{R})$ with $M^T J M = J$; navigates left-multiplication back to identity $I_{16}$.

---

## Key Mathematical & Architectural Highlights

1. **Certified 15-Action ISAs (`ACT_SIZES = {15}`)**:
   - `OP_0`: `OP_NOOP` ($I$, exact self-inverse, enabling idle ground-state signaling).
   - `OP_1`–`OP_14`: 14 certified non-trivial group generators in $SL(d)$ or $Sp(2n, \mathbb{R})$ with exact analytical inverse pairing in `INVERSE_TABLE[15]`.
   - Symplectic actions strictly preserve the bilinear metric: $G^T J G = J$ to machine precision ($< 10^{-11}$).
2. **Reverse-Order Left-Action Un-Scrambling**:
   - For word scrambling $M = G_{s_{k-1}} \dots G_{s_0}$ under left-action dynamics, the optimal cancellation trajectory traverses backwards:
     $$\text{action}_t = \text{inv\_table}[s_{k - 1 - t}] \quad (t = 0, \dots, k-1)$$
3. **Float32 Stability in Non-Compact Lie Groups**:
   - Hyperbolic Cartan torus scaling calibrated to $\alpha = 0.05$, bounding condition numbers $\kappa(M) < 100$ across $K_{\max} = 16$ word steps.
   - Double-precision (`double`) accumulation during reset scramble computation, rounded to `float` in state buffers.
   - Normalized Frobenius loss preventing reward gradient explosions.
4. **Finite-Horizon Undiscounted MDP ($\gamma = 1.0$)**:
   - Strict $T = 32$ horizon with step reward $R_{\text{step}} = \alpha (L_t - L_{t+1}) - c_{\text{step}}$, guaranteeing zero positive return on cycles and zero drift on idling.
5. **Universal 32-Byte AVX2 Memory Alignment**:
   - Observation size macro `OBS_SIZE` dynamically pads to multiples of 8 floats for all even dimensions $d \in \{2, 4, 8, 16\}$.
6. **Self-Paced Automatic Domain Randomization (ADR)**:
   - 4,096 parallel C environments maintain independent `lambda` counters and rolling success windows, dynamically expanding the Pareto frontier across $\lambda \in [0, 1]$.
7. **Constellation Algebraic Radar Screen**:
   - Visualizes the critical phase transition $\lambda^*$ by plotting $\lambda$ against Policy Entropy $H(\pi)$ in Constellation (`seethestars`).

---

## Directory Structure

```
noyer/
├── include/                 # Core modular C headers
│   ├── noyer_core.h        # 64-byte aligned ABI and problem descriptor
│   ├── noyer.h             # PufferLib C environment engine (c_*, puf_*)
│   ├── noyer_archive.h     # Go-Explore stepping-stone archive & attractor sweep
│   ├── noyer_vec.h         # OpenMP vectorized C simulation interface
│   ├── opcodes.h           # Certified 15-action ISAs and inverse tables
│   ├── invariants.h        # Lie defect, Frobenius, and invariant metrics
│   ├── homotopy.h          # Double-precision scramble accumulation and ADR
│   ├── engine.h            # AVX2 matmul and group action dispatch
│   ├── rewriter.h          # Online peephole rewrite tape manager
│   └── pufferenv.h         # Zero-dependency PufferLib 5.0 ABI contract
├── bin/                    # Standalone executables only (noyer_demo, bench_sps, test_*)
├── lib/                    # Shared libraries (libnoyer.so)
├── build/                  # Disposable compiler/pipeline workspace (.gitignore)
│   ├── obj/                # Intermediate compilation units (engine.o, rewriter.o, noyer_vec.o)
│   ├── gen/                # Generated C problem structs (*.c)
│   ├── certs/              # Mathematical proof certificates (*_certificate.json)
│   └── problems/           # Binary problem descriptors (*.bin)
├── bench/                  # Vector throughput benchmarks (bench_sps.c)
├── tests/                  # Functional unit and integration tests
├── include/                # Public C headers (noyer.h, noyer_core.h, engine.h...)
├── src/                    # High-performance C kernels & Python solver package
│   ├── engine.c            # AVX2/FMA 8x8 unrolled matmul and generic kernels
│   ├── rewriter.c          # Stack-based peephole rewriter
│   ├── noyer_vec.c         # Vectorized C environment with Go-Explore archive
│   ├── demo.c              # Standalone demo & interactive Raylib visualizer
│   └── noyer/              # Python solver & verification package
│       ├── cli.py          # Unified CLI (noyer solve / compile / bench / constellation)
│       ├── solver.py       # High-speed PPO instance solver & stagnation detector
│       ├── compiler.py     # JSON problem compiler & C struct generator
│       ├── verifier.py     # Double-precision certifier & refutation analyzer
│       ├── env_bridge.py   # Zero-copy ctypes bridge to lib/libnoyer.so
│       ├── constellation.py# Native Constellation cache compiler & launcher
│       └── tui.py          # Dynamic PufferLib 5.0 telemetry dashboard
├── problems/               # Canonical mathematical problem definitions (JSON)
├── vendor/                 # Self-contained third-party dependencies (Constellation)
├── resources/              # Desktop visualizer shaders, themes, and experiment cache
└── Makefile                # Standalone compilation, test, and linting system
```

---

## Quickstart & Verification

### 1. Build and Run Unit Tests
```bash
make test
```
*Outputs verification across all 14 mathematical unit test suites, Lie Solvability upper-triangularization, and 16x16 Symplectic recovery.*

### 2. Run High-Throughput SPS Benchmark (OpenMP)
```bash
uv run noyer bench --benchmark 1 --dim 8 --threads 16
```
*Executes 40,960,000 steps across 4,096 parallel environments, reporting multi-million SPS.*

### 3. Compile Binary Problem Targets
```bash
uv run noyer compile problems/putnam_1986_b6.json
```

### 4. Interactive Desktop Raylib Visualization
```bash
./bin/noyer_demo 0 8 0.3
```
*Displays live matrix heatmaps, the $\lambda$ curriculum meter, and interactive controls (Hold Left Shift + keys 0–9 / A–E).*

### 5. Launch Constellation 3D Experiment Visualizer
```bash
uv run noyer constellation
```
*Compiles the Pareto-frontier experiment cache and launches `bin/seethestars` to navigate high-dimensional training runs in 3D.*

---

## Example Problem: Putnam 1986 B6 (Symplectic Identity)

### Problem Statement
Let $A, B, C, D$ be $n \times n$ matrices with entries in a field $F$ such that:
1. $A B^T$ is symmetric ($A B^T = B A^T$)
2. $C D^T$ is symmetric ($C D^T = D C^T$)
3. $A D^T - B C^T = I_n$

Prove that:
$$A^T D - C^T B = I_n$$

### Symplectic Reduction
The conditions define the requirement that a block matrix $M \in \mathbb{R}^{2n \times 2n}$ belongs to the symplectic Lie group $Sp(2n, \mathbb{R})$:
$$M = \begin{pmatrix} A & B \\ C & D \end{pmatrix}, \quad \Omega = \begin{pmatrix} 0 & I_n \\ -I_n & 0 \end{pmatrix}$$

Expanding $M \Omega M^T = \Omega$ yields:
$$A B^T - B A^T = 0, \quad C D^T - D C^T = 0, \quad A D^T - B C^T = I_n$$
Because $M$ is symplectic, its inverse is $M^{-1} = -\Omega M^T \Omega$, which implies $M^T \Omega M = \Omega$.
The $(1, 2)$ block of $M^T \Omega M = \Omega$ is precisely:
$$A^T D - C^T B = I_n$$

In Noyer, this belongs to **Archetype 2: Symplectic Invariant Recovery**. For $n = 4$, the problem operates in active dimension $d = 2n = 8$.

### CLI Solving Pipeline

```bash
# 1. One-shot solve Putnam 1986 B6 (compiles to build/problems/ and trains PPO with Rich TUI)
uv run noyer solve problems/putnam_1986_b6.json

# 2. Run native C verification suite for Putnam 1986 B6
./bin/test_putnam_1986_b6

# 3. Run standalone demo loading the compiled problem descriptor
./bin/noyer_demo 1 8 0.3 build/problems/putnam_1986_b6.bin
```

