# PufferLib 5.0: Architecture, Integration & Training Guide

This guide explains how **PufferLib 5.0** works, how to write custom C environments adhering to the Ocean format, how to use PufferLib as an external dependency without copying repository files, and how to track telemetry and visualize sweeps using **Constellation**.

---

## 1. Architectural Overview: The 5.0 Paradigm Shift

### The "Purge Python" Transition
In PufferLib <= 4.0, PufferLib existed primarily as a Python package (`pip install pufferlib` or `uv add pufferlib`) that orchestrated environments using PyTorch and CleanRL.

In **PufferLib 5.0**, the architecture underwent a complete overhaul:
- **Zero Python Overhead**: Python was completely removed from the core training pipeline (`commit 92e321a5: Purge python`). There is **no `pyproject.toml` or `setup.py`** in PufferLib 5.0.
- **Pure Native C11 / CUDA C++**: The entire training loop (vectorized environments, PPO/V-trace learner, actor-critic network, optimizer, logging, and evaluation) is implemented in native C11 and CUDA C++ (`src/pufferl.cu`, `src/algo.cu`, `src/pufferenv.h`).
- **Extreme SPS**: By eliminating Python GIL, interpreter overhead, and tensor conversion boundaries, PufferLib 5.0 achieves tens of millions of steps per second (SPS) on modern GPUs.

> [!IMPORTANT]
> Because PufferLib 5.0 does not contain `pyproject.toml` or `setup.py`, running `uv add pufferlib` or `uv pip install git+https://github.com/pufferai/pufferlib@5.0` will fail with:
> `error: does not appear to be a Python project, as neither pyproject.toml nor setup.py are present`.
> 
> The best practice for PufferLib 5.0 is to use it as a **native C/CUDA dependency** (e.g. via a Git submodule or external directory pointer), or invoke the compiled native binary from your orchestration scripts.

---

## 2. Project Layout as an External Dependency

To use PufferLib as a dependency without duplicating files into your project, organize your destination repository like this:

```text
my_project/
├── vendor/
│   └── pufferlib/              # Git submodule pointing to pufferai/pufferlib (branch 5.0)
├── envs/
│   └── my_atari.h              # Your C game environment (Ocean format)
├── config/
│   ├── default.ini             # Base training configuration (from pufferlib/config/default.ini)
│   └── my_atari.ini            # Environment & training overrides
├── Makefile                    # Build script compiling trainer against pufferlib
└── (optional: pyproject.toml)  # If your project uses uv for other tools/data analysis
```

### Adding PufferLib as a Git Submodule
In your destination project:
```bash
git submodule add -b 5.0 https://github.com/pufferai/pufferlib vendor/pufferlib
git submodule update --init --recursive
```
*(Alternatively, you can keep PufferLib in an external path such as `../pufferlib` and set an environment variable `PUFFERLIB_DIR=/path/to/pufferlib`.)*

---

## 3. The PufferLib 5.0 C Environment Contract (`pufferenv.h`)

All environments in PufferLib 5.0 (located in `ocean/`) are single-header or modular C files that implement the interface specified in [`src/pufferenv.h`](file:///home/gauss/code/pufferlib/src/pufferenv.h).

### Required Macro Definitions
Before or at the top of your environment header:
```c
// 1. Observation vector length per agent
#define OBS_SIZE 118

// 2. Number of discrete action heads
#define NUM_ATNS 1

// 3. Classes per action head (array literal)
#define ACT_SIZES {3}
```

### Required Typedef & Header Inclusion
```c
// Supports bf16 native training or float32 fallback
#if defined(from_float) && !defined(PRECISION_FLOAT)
typedef precision_t obs_t;
#else
typedef float obs_t;
#endif

#include "pufferenv.h"
```

### Required Data Structures
Your environment must declare:
1. `struct Log`: Contains metrics for telemetry.
   ```c
   struct Log {
       float perf;
       float score;
       float episode_return;
       float episode_length;
       float n;
   };
   ```
2. `struct Env`: The primary environment state struct. Must contain:
   - `Log log;`
   - `Agent agents[NUM_AGENTS];` (where each `Agent` holds observation, action, reward, terminal, and mask pointers)
   - `int num_agents;`
   - Any game-specific state (paddle positions, ball velocities, tiles, etc.).

### Required Lifecycle API Functions
PufferLib's vectorizer and trainer invoke the following functions:
- `void puf_init(Env* env, Dict* kwargs)`: Parses configuration kwargs using `dict_get(kwargs, "key")` and allocates game resources.
- `void puf_reset(Env* env)`: Resets episode state and fills `env->agents[0].observations`.
- `void puf_step(Env* env)`: Reads `env->agents[0].actions`, advances the simulation, sets `env->agents[0].rewards` and `env->agents[0].terminals`. If terminated, increments `log` statistics, resets the game state, and fills the next observation.
- `void puf_log(Log* log, Dict* out)`: Exports accumulated episode telemetry into the dictionary via `dict_set(out, "key", value)`.
- `void puf_close(Env* env)`: Frees allocated game memory.
- `void puf_render(Env* env)`: (Optional) Renders visuals using Raylib for human play or evaluation.

---

## 4. Minimal Atari C Environment Example (`envs/my_atari.h`)

Below is a complete, minimal implementation of a custom Atari-like environment following the Ocean standard:

```c
#pragma once
#include <stdlib.h>
#include <math.h>
#include <assert.h>
#include <string.h>

#define OBS_SIZE 6
#define NUM_ATNS 1
#define ACT_SIZES {3}  // 0: NOOP, 1: LEFT, 2: RIGHT

#if defined(from_float) && !defined(PRECISION_FLOAT)
typedef precision_t obs_t;
#else
typedef float obs_t;
#endif

#include "pufferenv.h"

struct Log {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    float n;
};

struct Env {
    Log log;
    Agent agents[1];
    int num_agents;

    // Game state
    float paddle_x;
    float ball_x;
    float ball_y;
    float ball_vx;
    float ball_vy;
    int score;
    int tick;
};

static void compute_obs(Env* env) {
    obs_t* obs = env->agents[0].observations;
    obs[0] = env->paddle_x;
    obs[1] = env->ball_x;
    obs[2] = env->ball_y;
    obs[3] = env->ball_vx;
    obs[4] = env->ball_vy;
    obs[5] = (obs_t)env->score;
}

void puf_init(Env* env, Dict* kwargs) {
    env->num_agents = 1;
    env->agents[0].policy = 0;
    puf_reset(env);
}

void puf_reset(Env* env) {
    env->paddle_x = 0.5f;
    env->ball_x = 0.5f;
    env->ball_y = 0.1f;
    env->ball_vx = 0.01f;
    env->ball_vy = 0.02f;
    env->score = 0;
    env->tick = 0;
    compute_obs(env);
}

void puf_step(Env* env) {
    env->agents[0].rewards[0] = 0.0f;
    env->agents[0].terminals[0] = 0.0f;

    // Apply action
    float action = env->agents[0].actions[0];
    if (action == 1.0f) env->paddle_x -= 0.03f;
    if (action == 2.0f) env->paddle_x += 0.03f;

    // Clamp paddle
    if (env->paddle_x < 0.0f) env->paddle_x = 0.0f;
    if (env->paddle_x > 1.0f) env->paddle_x = 1.0f;

    // Advance ball
    env->ball_x += env->ball_vx;
    env->ball_y += env->ball_vy;

    if (env->ball_x <= 0.0f || env->ball_x >= 1.0f) env->ball_vx = -env->ball_vx;
    if (env->ball_y <= 0.0f) env->ball_vy = -env->ball_vy;

    // Paddle collision
    if (env->ball_y >= 0.9f && fabsf(env->ball_x - env->paddle_x) < 0.15f) {
        env->ball_vy = -fabsf(env->ball_vy);
        env->score += 1;
        env->agents[0].rewards[0] = 1.0f;
    }

    env->tick++;

    // Terminal condition (ball drops below paddle or timeout)
    if (env->ball_y > 1.0f || env->tick >= 1000) {
        env->agents[0].terminals[0] = 1.0f;
        env->log.score = (float)env->score;
        env->log.episode_return = (float)env->score;
        env->log.episode_length = (float)env->tick;
        env->log.perf = (float)env->score;
        env->log.n += 1.0f;
        puf_reset(env);
    } else {
        compute_obs(env);
    }
}

void puf_log(Log* log, Dict* out) {
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "perf", log->perf);
    dict_set(out, "n", log->n);
}

void puf_close(Env* env) {
    // Free any heap memory allocated in puf_init
}

void puf_render(Env* env) {
    // Optional Raylib drawing implementation
}
```

---

## 5. Configuration Files (`config/*.ini`)

PufferLib loads configuration using INI files parsed by [`src/ini.h`](file:///home/gauss/code/pufferlib/src/ini.h).
When launching a trainer for `ENV_NAME=my_atari`, PufferLib automatically loads:
1. `config/default.ini`
2. `config/my_atari.ini`

### `config/my_atari.ini`
Create an overlay configuration file in your project:
```ini
[base]
env_name = my_atari
checkpoint_interval = 200

[vec]
total_agents = 4096
num_threads = 8

[policy]
hidden_size = 128
num_layers = 4

[train]
gpus = 1
total_timesteps = 10_000_000
learning_rate = 0.005
gamma = 0.99
gae_lambda = 0.95
minibatch_size = 4096
horizon = 64

[env]
num_agents = 1
```

---

## 6. Compiling the Trainer Without Modifying PufferLib

Here is a standalone `Makefile` for your destination project that uses PufferLib 5.0 as a dependency:

```makefile
PUFFER_DIR ?= ./vendor/pufferlib
CUDA_HOME  ?= /usr/local/cuda
RAYLIB_DIR ?= $(PUFFER_DIR)/raylib-5.5_linux_amd64

ENV_NAME   = my_atari
ENV_HEADER = $(CURDIR)/envs/my_atari.h
TARGET     = puffer_$(ENV_NAME)

NVCC       = $(CUDA_HOME)/bin/nvcc
NVCC_FLAGS = -O2 --threads 0 -std=c++17 -arch=native \
             -DPUFFERLIB_BUILD_MAIN \
             -DENV_HEADER=\"$(ENV_HEADER)\" \
             -DENV_NAME=$(ENV_NAME) \
             -DPUFFER_ENV_NAME=\"$(ENV_NAME)\" \
             -Xcompiler=-DPLATFORM_DESKTOP \
             -Xcompiler=-fopenmp \
             -Xcompiler=-Wno-narrowing \
             -Xcompiler=-Wno-unreachable-code \
             --diag-suppress=2361 --diag-suppress=111 --diag-suppress=128

INCLUDES   = -I$(PUFFER_DIR) \
             -I$(PUFFER_DIR)/src \
             -I$(PUFFER_DIR)/vendor \
             -I$(RAYLIB_DIR)/include \
             -I$(CUDA_HOME)/include \
             -I$(CURDIR)/envs

LDFLAGS    = -L$(CUDA_HOME)/lib64 \
             -L$(RAYLIB_DIR)/lib -lraylib \
             -lcudart -lnccl -lnvidia-ml -lcublas -lcusolver -lcurand \
             -lm -lpthread -lomp5 -lGL

all: $(TARGET)

$(TARGET): $(ENV_HEADER) config/default.ini config/$(ENV_NAME).ini
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $(PUFFER_DIR)/src/pufferl.cu $(LDFLAGS) -o $(TARGET)

clean:
	rm -f $(TARGET)
```

Compile with:
```bash
make
```

---

## 7. Running Training, Evaluation, and Sweeps

### 1. Training a Model
Run the compiled binary:
```bash
./puffer_my_atari train
```
To override hyperparameters on the command line:
```bash
./puffer_my_atari train \
    --train.total_timesteps=20_000_000 \
    --train.learning_rate=0.003 \
    --vec.total_agents=8192
```

During training, PufferLib displays an ASCII dashboard showing:
- Real-time **SPS** (Steps Per Second)
- **Losses** (policy loss, value loss, entropy, KL divergence)
- **Environment metrics** (score, episode return, length)
- **Checkpoints** saved to `checkpoints/my_atari/<run_id>/model_*.bin`
- **Telemetry logs** written to `logs/my_atari/<run_id>.ini`

### 2. Evaluating a Trained Checkpoint
Run visual evaluation:
```bash
./puffer_my_atari eval checkpoints/my_atari/<run_id>/model_latest.bin
```
For headless benchmarking:
```bash
./puffer_my_atari eval checkpoints/my_atari/<run_id>/model_latest.bin --headless
```

### 3. Running Hyperparameter Sweeps
PufferLib 5.0 includes **Protein**, a Bayesian hyperparameter sweep engine built into the C/CUDA trainer:
```bash
./puffer_my_atari sweep
```

---

## 8. Telemetry & Tracking via Constellation

PufferLib 5.0 provides **Constellation**, an interactive GPU-accelerated 3D/2D visualizer for telemetry, sweeps, and hyperparameter landscapes.

### How Telemetry Works
1. Every training run outputs an INI log: `logs/my_atari/<run_id>.ini`.
2. The log file records all hyperparameters, runtime durations, and downsampled curves in `[metrics]`.

### Building and Launching Constellation
You can build the Constellation tools directly from the PufferLib dependency:

```bash
# 1. Build the log cache utility
clang -O2 -I$(PUFFER_DIR)/src src/constellation.c -o cache_data -DPUFFER_CACHE_DATA

# 2. Build the Constellation GUI visualizer
clang -O2 -I$(PUFFER_DIR)/src -I$(RAYLIB_DIR)/include \
    $(PUFFER_DIR)/src/constellation.c \
    $(RAYLIB_DIR)/lib/libraylib.a \
    -lm -lpthread -lGL -DPLATFORM_DESKTOP \
    -o seethestars
```
*(Or simply run `./build.sh cache_data` and `./build.sh constellation` inside the `vendor/pufferlib` directory).*

### Viewing Telemetry
```bash
# Step 1: Scan your logs/ directory and compile into experiments cache
./cache_data

# Step 2: Launch the interactive Constellation dashboard
./seethestars
```

`seethestars` renders:
- High-dimensional hyperparameter response surfaces
- Pareto frontiers between compute (TFLOPs / SPS) and task performance
- Interactive 3D point cloud orbit controls using Raylib and OpenGL GLSL shaders (`resources/constellation/point_particle_330.fs`, etc.).

---

## 9. Best Practices Summary (PufferLib 5.0 Idioms)

1. **Keep Environments Header-Only**: Follow PufferLib's design philosophy—treat headers as self-contained implementations (`.h`), avoiding unnecessary forward declarations or class hierarchies.
2. **Preallocate Memory at Init**: Allocate state in `puf_init` or static arrays in `struct Env`. Avoid any `malloc`/`free` calls during `puf_step`.
3. **Use Zero-Copy Observation Buffers**: Ensure `obs_t` typedef matches your compilation precision (`precision_t` for bf16; `float` for f32) so observation transfer to CUDA memory is a direct memory copy.
4. **INI Overrides for Experimentation**: Maintain base values in your project's `config/<env>.ini` and override them cleanly via CLI arguments (`--train.learning_rate=...`) rather than recompiling.
5. **No Python Dependency Required**: Keep your core training loop native. If you must use `uv` and Python for external workflow scripting, treat `./puffer_my_atari` as a compiled subprocess rather than trying to import a Python wheel.
