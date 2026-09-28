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
│   ├── noyer.h             # 64-byte aligned ABI and problem descriptor
│   ├── opcodes.h           # Certified 15-action ISAs and inverse tables
│   ├── invariants.h        # Frobenius, lower-triangular, and symplectic defect metrics
│   ├── homotopy.h          # Double-precision scramble accumulation and ADR
│   ├── engine.h            # AVX2 matmul and group action dispatch
│   ├── rewriter.h          # Online peephole rewrite tape manager
│   ├── pufferenv.h         # Zero-dependency PufferLib 5.0 ABI contract
│   └── ini.h               # High-performance INI configuration parser
├── src/                    # High-performance C kernels
│   ├── engine.c            # AVX2/FMA 8x8 unrolled matmul and generic kernels
│   └── rewriter.c          # Stack-based peephole rewriter
├── ocean/noyer/            # PufferLib 5.0 Ocean environment
│   ├── noyer.h             # PufferLib 5.0 C environment (puf_*, c_*)
│   └── noyer.c             # Standalone desktop executable & interactive Raylib visualizer
├── vendor/                 # Self-contained third-party dependencies
│   └── constellation/      # Local Constellation radar visualizer (seethestars)
├── resources/              # Project runtime data
│   └── constellation/      # Local Constellation radar telemetry exports
├── config/                 # Configuration
│   └── noyer.ini           # Training configuration (4096 agents, gamma=1.0)
├── tests/                  # C verification test suite
│   ├── test_noyer_c.c      # Core mathematical and algorithmic unit tests
│   ├── test_lie_solvability.c # Benchmark 1 verification
│   ├── test_symplectic_16.c   # Benchmark 2 verification
│   └── bench_sps.c         # Multi-threaded OpenMP throughput benchmark
├── scripts/                # Python tooling (managed with uv)
│   ├── problem_compiler.py # Compiles targets into 64-byte aligned binary descriptors
│   ├── benchmark_sps.py    # Python SPS benchmark with rich terminal tables
│   ├── constellation_bridge.py # Bridges logs to Constellation radar format
│   └── launch_constellation.sh # Launches local Constellation algebraic radar
└── Makefile                # Standalone compilation system (C binaries + seethestars)
```

---

## Quickstart & Verification

### 1. Build and Run Unit Tests
```bash
make test
```
*Outputs verification across all 6 mathematical unit test suites, Lie Solvability upper-triangularization, and 16x16 Symplectic recovery.*

### 2. Run High-Throughput SPS Benchmark (OpenMP)
```bash
uv run python scripts/benchmark_sps.py --benchmark 1 --dim 8 --threads 16
```
*Executes 40,960,000 steps across 4,096 parallel environments, reporting multi-million SPS.*

### 3. Compile Binary Problem Targets
```bash
uv run python scripts/problem_compiler.py --problem solvable --dim 8 --out problems/solvable_d8.bin
uv run python scripts/problem_compiler.py --problem symplectic --dim 16 --out problems/symplectic_d16.bin
```

### 4. Interactive Desktop Raylib Visualization
```bash
./bin/noyer_demo 0 8 0.3
```
*Displays live matrix heatmaps, the $\lambda$ curriculum meter, and interactive controls (Hold Left Shift + keys 0–9 / A–E).*

### 5. Launch Constellation Algebraic Radar
```bash
./scripts/launch_constellation.sh
```
*Launches `seethestars` to observe the critical phase transition $\lambda^*$ across algebraic space.*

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

### CLI Bash Commands

```bash
# 1. Compile problem JSON into an 18,496-byte 64-byte aligned binary descriptor and C struct
uv run python scripts/problem_compiler.py \
  --spec problems/putnam_1986_b6.json \
  --out problems/putnam_1986_b6.bin \
  --export-c problems/putnam_1986_b6.c

# 2. Run step-by-step solver and extract the un-scrambling certificate word
uv run python scripts/solve_putnam_1986_b6.py

# 3. Run native C verification suite for Putnam 1986 B6
./bin/test_putnam_1986_b6

# 4. Run standalone demo loading the binary problem descriptor
./bin/noyer_demo 1 8 0.3 problems/putnam_1986_b6.bin
```

