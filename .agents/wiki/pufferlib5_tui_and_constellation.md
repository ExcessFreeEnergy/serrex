# PufferLib 5.0 Architecture: TUI, Constellation & Ocean Environments

**Document Version**: 1.0  
**Scope**: Technical Specification & Architectural Reference for PufferLib 5.0 Integration in Project Serrex  
**Target Audience**: Antigravity Agents, Core Developers, Systems Engineers

---

## Executive Summary

PufferLib underwent a fundamental paradigm shift between **v4.0** and **v5.0**:
- **PufferLib 4.0** was a **Python-first** library (`pufferlib.pufferl`, `pufferlib.torch_pufferl`) using Python's `rich` library to render the terminal UI, Python-based experiment tracking, and flat C structs for environments.
- **PufferLib 5.0** is an ultra-high-throughput **native C/CUDA engine** (`src/pufferl.cu`, `src/puffercpu.c`, `src/constellation.c`). In 5.0, core execution, vectorization, TUI rendering, and experiment visualization are implemented directly in native C/CUDA. The Python interface exists primarily as a compiled C extension (`_C.so`) exposing memory-mapped tensor buffers and low-level execution primitives (`PuffeRL`, `VecEnv`, `Allocator`).

This document describes the **ideal state** of PufferLib 5.0's TUI, Constellation experiment visualizer, and Ocean C environment architecture, contrasts it with legacy 4.0 patterns, and establishes the blueprint for Project Serrex.

---

## 1. PufferLib 5.0 Terminal UI (TUI) Specification

### 1.1 Native Implementation Architecture
In PufferLib 5.0, the TUI is implemented in native C within `src/pufferl.cu` via `puf_dashboard_print()` (lines 2200–2400). It operates without Python runtime overhead, directly inspecting the trainer's telemetry dictionaries (`Dict* log`).

```
╭──────────────────────────────────────────────────────────────────────────────╮
│ PufferLib 5.0                🐡              GPU:  88%   VRAM: 4.2/24G   RAM: 3.1G  │
│                                                                              │
│ Summary          Value    Evaluate    42ms  58%    Losses             Value  │
│ Env        jacobson_d8      Model     18ms  25%    policy            0.0142  │
│ Params          297.4K      Env       20ms  28%    value             0.0089  │
│ Steps            12.8M      Copy       4ms   5%    entropy           0.1841  │
│ SPS             6.23M     Train       30ms  42%    old_kl            0.0012  │
│ Epoch              42       Model     26ms  36%    kl                0.0018  │
│ Uptime          2.05s       Misc       4ms   6%    clipfrac          0.0210  │
│ To go           4.81s                                                        │
│                                                                              │
│ current_loss              0.000000    episode_return                 98.50   │
│ min_loss                  0.000000    archive_milestones                18   │
│ archive_min               0.000000    status                        SOLVED   │
╰──────────────────────────────────────────────────────────────────────────────╯
```

### 1.2 Core Design Principles of the 5.0 TUI

1. **Animated Pufferfish Header**:
   - An animated blowfish glyph (`🐡`) traverses horizontally across the cyan-bordered banner based on the active render tick (`fish_pos = (fish_span - 3) - (frame++ % (fish_span - 2))`).
   - Hardware stats (`GPU %`, `VRAM used / total`, `RAM`) are right-aligned on the top bar.

2. **Three-Column Performance Grid**:
   - **Column 1 (Summary)**: `Env`, `Params` (compact K/M/B), `Steps`, `SPS`, `Epoch`, `Uptime`, `To go` (estimated time to completion based on current SPS).
   - **Column 2 (Evaluate & Train Breakdown)**:
     - `Evaluate`: Total rollout duration and % of cycle.
       - `  Model`: Policy forward inference time.
       - `  Env`: C-SIMD vector step execution time.
       - `  Copy`: Zero-copy memory view / tensor transfer time.
     - `Train`: Total optimizer update duration and % of cycle.
       - `  Model`: Backward pass and gradient step time.
       - `  Misc`: Advantage estimation (GAE) and buffer reshaping.
   - **Column 3 (Losses)**:
     - Standard PPO metrics: `policy`, `value`, `entropy`, `old_kl`, `kl`, `clipfrac`.

3. **Zero-Hardcoding Dynamic User Metrics**:
   - **Crucial 5.0 Feature**: The TUI **never hardcodes environment-specific metrics**.
   - Instead, the dashboard scans all telemetry keys starting with `env/` (excluding `env/n`), strips the `env/` prefix, and dynamically arranges them into two balanced, aligned columns:
     ```c
     printf("│ %-25.25s %9.9s   %-25.25s %9.9s │", key1, val1, key2, val2);
     ```
   - Small defect values (`< 0.001`) automatically format with scientific notation or 6 decimal places (`%.6f`), returns with `%.2f`, and milestones with integer formatting.

4. **Synchronized Update & Responsive Terminal Awareness**:
   - Emits ANSI escape sequence `\033[?2026h` for synchronized terminal frame buffer updates (preventing flicker).
   - If terminal width is `< 80` columns or height is `<= 10` rows, it seamlessly switches to a one-line compact summary:
     ```text
     PufferLib 5.0  env=jacobson_dim8  steps=12.8M  SPS=6.23M  score=1.000  to_go=4.8s
     ```

---

## 2. PufferLib 5.0 Constellation (Experiment Tracking & 3D Visualization)

### 2.1 The Constellation Pipeline
Constellation in PufferLib 5.0 is an interactive 3D sweep visualizer built on Raylib and OpenGL (`src/constellation.c`, compiling to `bin/seethestars`). It visualizes hyperparameter-loss Pareto frontiers, training trajectories, and compute efficiency.

```mermaid
flowchart LR
    A["PPO Training Runs<br/>(serrex solve --track)"] -->|"Writes logs"| B["logs/<env_name>/<run_id>.ini"]
    B -->|"cache_data / serrex constellation"| C["resources/constellation/experiments.ini"]
    C -->|"Interactive 3D Render"| D["seethestars (OpenGL / Raylib)"]
```

### 2.2 Log File Format (`logs/<env>/<run_id>.ini`)
During training, every run logs its configuration and epoch series into a structured `.ini` file:

```ini
[base]
env_name = putnam_1986_b6
run_id = sweep_1727618290_0001
active_dim = 8
loss_mode = LOSS_SYMPLECTIC_IDENTITY

[train]
learning_rate = 0.0003
horizon = 32
total_timesteps = 10000000
num_envs = 1024
arch = resnet
depth = 8
hidden_dim = 128

[metrics]
agent_steps = 32768, 65536, 98304, 131072
uptime = 0.08, 0.16, 0.24, 0.32
env/score = 0.0, 0.25, 0.75, 1.0
env/current_loss = 1.500000, 0.625000, 0.125000, 0.000000
env/min_loss = 1.500000, 0.625000, 0.125000, 0.000000
loss/policy = 0.041, 0.028, 0.015, 0.002
loss/value = 0.120, 0.080, 0.035, 0.001
loss/entropy = 0.280, 0.250, 0.180, 0.090
SPS = 412000, 420000, 418000, 425000
```

### 2.3 Cache Aggregator (`cache_data`)
- Scans `logs/` (or `experiments/`) across all problem instances.
- Filters non-dominated Pareto runs (or preserves all runs with `--full`).
- Computes FLOPs and parameter counts:
  $$\text{Parameters} = 3 \times H^2 \times L$$
  $$\text{TFLOPs} = 6 \times \text{Parameters} \times \text{ReplayRatio} \times \text{Steps}$$
- Outputs unified cache `resources/constellation/experiments.ini`.

### 2.4 Interactive 3D Visualizer (`seethestars`)
- **3D Particle Cloud**: Each training run is a point particle in 3D coordinate space $(X, Y, Z)$ colored by performance/score ($C$).
- **Dropdown Axis Controls**: Interactive Raygui dropdowns allow mapping any axis to:
  `Uptime`, `Agent Steps`, `Parameters`, `TFLOPs`, `Score`, `Loss`, `Learning Rate`, `Entropy Coef`, etc.
- **Orbital Camera**: Left-click to orbit, mouse wheel to zoom, right-click on any point to inspect tooltips and copy exact hyperparameters to clipboard.
- **Hyperparameter Box Plots**: Displays distribution and sensitivity of hyperparameters across top-performing runs.

---

## 3. PufferLib 5.0 Ocean Environment Architecture

### 3.1 The Canonical `Agent` Struct
In PufferLib 4.0, environments stored loose flat pointers on `Env`:
```c
// DEPRECATED PufferLib 4.0 Layout:
struct Env {
    Log log;
    float* observations;
    float* actions;
    float* rewards;
    float* terminals;
    ...
};
```

In PufferLib 5.0 (`src/pufferenv.h` & `ocean/template/template.h`), this is standardized into an explicit `Agent` abstraction supporting multi-agent, policy routing, and action masks:
```c
// Canonical PufferLib 5.0 Layout:
typedef struct Agent {
    obs_t* observations;
    float* actions;
    float* rewards;
    float* terminals;
    unsigned char* action_mask;
    int policy;
} Agent;

struct Env {
    Client* client;
    Log log;
    Agent agents[1];      // In single-agent envs: agents[0]
    int num_agents;
    int tag;
    int boundary_reached;
    ...
};
```

### 3.2 Canonical Lifecycle Callbacks
Every PufferLib 5.0 environment exposes six standardized C functions:
1. `void puf_init(Env* env, Dict* kwargs)`: Parses configuration from dictionary and allocates internal buffers.
2. `void puf_reset(Env* env)`: Resets agents to initial state distribution and writes initial observations.
3. `void puf_step(Env* env)`: Applies actions from `env->agents[i].actions`, updates environment state, writes rewards, terminals, and next observations.
4. `void puf_render(Env* env)`: Raylib-based visual rendering (optional).
5. `void puf_close(Env* env)`: Frees resources and closes open windows.
6. `void puf_log(Log* log, Dict* out)`: Copies episode statistics (`score`, `perf`, `episode_return`, `n`) to dictionary.

---

## 4. Architectural Analysis & Resolution for Project Serrex

### 4.1 Resolving the Dependency Misconception
- **Observation**: It is tempting to think we can run `uv add pufferlib` and do `import pufferlib.tui` or `import pufferlib.constellation`.
- **Reality**:
  1. PyPI hosts only `pufferlib==3.0.0` (which is legacy, incompatible with Python 3.11/3.12, and predates Ocean/Constellation).
  2. In PufferLib 5.0, `pufferlib` is **not a Python package containing TUI or Constellation modules**. The Python package in 5.0 contains only compiled C++ bindings (`_C.so`) for tensor management.
  3. Constellation in 5.0 is written in C (`src/constellation.c`) and built into a native ELF binary (`bin/seethestars`).
  4. The TUI in 5.0 is implemented in C within `src/pufferl.cu`.

### 4.2 Deduplication Strategy: "Import / Standardize, Don't Re-invent"

Instead of maintaining brittle, vibecoded mirror scripts, Serrex adopts the standard PufferLib 5.0 operational protocols:

1. **TUI**:
   - Refactor `src/serrex/tui.py` to be a pure, lightweight 5.0 telemetry formatter:
     - Remove all hardcoded math metric rows (`current_loss`, `min_loss_achieved`, etc.).
     - Dynamically parse and format all `env/*` keys from the solver's dictionary into two balanced columns matching PufferLib 5.0.
     - Add animated pufferfish header, hardware stats (GPU/VRAM/RAM), and compact mode fallback.

2. **Constellation**:
   - **Delete** `scripts/constellation_bridge.py` (which generated fake simulated numbers).
   - Add standard `--track` / `--experiment <name>` logging to `serrex solve`, writing real training runs to `experiments/<problem>/<run_id>.ini`.
   - Implement `uv run serrex constellation [--logdir experiments/]` to compile the cache and launch `bin/seethestars`.

3. **Ocean Environment**:
   - Refactor `include/serrex.h` to embed `Agent agents[1]` matching `src/pufferenv.h`.
   - Retain zero-cost pointer accessors (`env->observations = env->agents[0].observations`) to ensure AVX2 SIMD routines run at full throughput (> 6.2M SPS).
