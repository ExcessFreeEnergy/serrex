# PufferLib High-Performance RL: Architecture & Best Practices Guide

This document captures architectural design patterns, C ABI specifications, and training stability best practices for developing ultra-high-throughput (>50M SPS) reinforcement learning environments using PufferLib and vectorized Actor-Critic (PPO).

These patterns are extracted from breakthrough C vector implementations capable of mastering extreme horizons ($k \ge 1000+$ steps) with discrete action spaces and deterministic or stochastic transitions.

---

## 1. PufferLib C Environment Memory Architecture

PufferLib achieves zero-copy execution between C simulations and PyTorch/CUDA neural networks by mapping memory directly through `ctypes` or shared host/device pointers.

### The Unified Environment Struct (`struct Env`)
Every simulation environment in C must maintain a strict, contiguous memory layout:

```c
typedef struct Log {
    float perf;                 // Normalized task performance [0.0, 1.0]
    float score;                // Domain-specific raw score
    float episode_return;       // Cumulative undiscounted return
    float episode_length;       // Steps per episode
    float success_rate;         // Binary success fraction
    float n;                    // Episode count for batch aggregation
} Log;

struct Env {
    Log log;                    // Embedded episode telemetry
    Agent agents[1];            // Single or multi-agent PufferLib agent handles
    int num_agents;
    
    // Curriculum & Scaffolding
    float scaffolding_ratio;    // Fraction of episodes starting in advanced states
    bool is_scaffolding;        // Flag for current episode curriculum mode
    
    // Episode Progress
    int tick;                   // Step counter in current episode
    int max_episode_ticks;      // Dynamic or static horizon cap
    float episode_reward;       // Running return accumulator
    
    // State Caching
    bool state_changed;         // Dirty flag to skip redundant observation updates
    bool terminal_cached;       // Cached terminal evaluation
    unsigned int rng;           // Fast per-environment LCG / xorshift PRNG state
    
    // Domain State Buffer
    // ... contiguous domain state representation ...
};
```

### Observation Precision Switching (`obs_t`)
For mixed-precision training (e.g. `bfloat16` or FP16) and CUDA graph capture, environments should decouple the C observation storage type:

```c
#if defined(from_float) && !defined(PRECISION_FLOAT)
typedef precision_t obs_t;
#else
typedef float obs_t;
#endif
```
This allows the C environment to write directly into the PyTorch trainer's input tensors without intermediate casting or host-to-device conversions.

---

## 2. Standard PufferLib C Lifecycle Hooks

Every native C environment module exposes standard lifecycle entry points:

| Function | Signature | Responsibility |
| :--- | :--- | :--- |
| `puf_init` | `void puf_init(Env* env, Dict* kwargs)` | Initializes hyper-parameters, scaffolding ratios, and agent slots. |
| `puf_reset` | `void puf_reset(Env* env)` | Resets state, determines curriculum/scaffolding mode, and writes initial observation. |
| `puf_step` | `void puf_step(Env* env)` | Reads action from `agents[0].actions`, transitions state, writes reward/terminal, and auto-resets on completion. |
| `puf_render` | `void puf_render(Env* env)` | Raylib or headless window visualization. |
| `puf_close` | `void puf_close(Env* env)` | Deallocates external window or resource handles. |
| `puf_log` | `void puf_log(Log* log, Dict* out)` | Exports accumulated statistics to the Python logging harness. |

### Auto-Reset Contract
In high-throughput vectorized PPO, vector environments **must auto-reset** within `puf_step()` when an episode reaches terminal condition (`terminals[0] == 1`):
```c
if (env->agents[0].terminals[0]) {
    add_log(env);       // Push metrics to episode accumulator
    puf_reset(env);     // Immediately re-initialize state and write fresh observation
}
```
This guarantees that rollout buffers are always populated with valid observations for the subsequent timestep, eliminating pipeline bubbles or synchronization stalls across parallel environments.

---

## 3. Reverse Scaffolding Curriculum & The Isolation Guard

Extreme-horizon problems ($k \ge 100+$ steps) present severe exploration bottlenecks. If the agent only encounters critical endgame decisions once every 1,000 steps, credit assignment fails and the policy drifts into chaos.

### Reverse Scaffolding Pattern
Initialize a controllable fraction of environments (`scaffolding_ratio`) near the goal state:
1. **Endgame Practice**: By spawning 2 to 6 steps away from the ground state/goal, the agent frequently practices precision terminal maneuvers.
2. **Dynamic Advantage Gradient**: As endgame transitions are mastered, PPO value functions backpropagate stable baseline estimates to intermediate and opening states.

### The Critical Metric Isolation Guard
```c
void add_log(Env* env) {
    // CRITICAL: Scaffolding runs distort true benchmark statistics, so skip logging!
    if (env->is_scaffolding) return;

    env->log.score += env->domain_score;
    env->log.perf += calculate_perf(env);
    env->log.episode_length += (float)env->tick;
    env->log.episode_return += env->episode_reward;
    env->log.n += 1.0f;
}
```
**Why This Guard is Mandatory**:
* If an environment initialized 2 steps from the goal hits the terminal state, declaring a "problem solve" or logging a 100% win rate would produce a **false certificate**.
* Scaffolding episodes exist solely to generate gradient signals and GAE advantage updates.
* **Rule**: Only non-scaffolded episodes (initialized from true starting problem conditions) are permitted to record benchmark wins, update curriculum thresholds, or emit formal certificates.

---

## 4. Scale-Invariant Reward Shaping

Monolithic linear rewards or unbounded exponential bonuses break PPO value prediction over long horizons:
* Exponential scaling causes massive gradient spikes that destabilize neural network weights.
* Linear delta progress vanishing ($\Delta L \to 10^{-8}$) causes policies to become blind near high-precision endpoints.

### Best Practice: Scale-Invariant Log-Ratio Progress Rewards
For continuous or discrete optimization problems with defect metric $L(S)$, scale-invariant log-ratio rewards provide uniform gradient pressure across orders of magnitude:
$$R(S_t, S_{t+1}) = \ln\left(\frac{L(S_t) + \epsilon}{L(S_{t+1}) + \epsilon}\right) - c_{\text{step}}$$
* A move from $L=10 \to 1$ yields reward $\approx \ln(10) - c_{\text{step}} = +2.29$.
* A move from $L=10^{-8} \to 10^{-9}$ yields the exact same $+2.29$.
* Dynamic range is permanently bounded, preventing value function clipping artifacts and advantage collapse.

### Separation of Concerns: Step, Invalid Move, and Terminal Penalties
1. **Step Cost ($c_{\text{step}} = 0.005 \dots 0.01$)**: Discourages aimless cycles and infinite loops.
2. **Invalid Action Penalty ($-0.05$)**: Lightly discourages illegal transitions without dominating the value landscape.
3. **Catastrophic Terminal Penalty ($-1.0$)**: Severe boundary violation (e.g. board jam, manifold shearing, collision). Overrides regular step rewards to anchor negative state value.

---

## 5. State Caching & Performance Optimizations

High SPS (>10M per CPU core or >50M on GPU) requires minimizing memory writes and branch mispredictions:

### 1. State Invalidation Flags (`state_changed`)
Only recompute complex feature reductions or rewrite observation buffers if the environment state actually changed:
```c
if (did_transition) {
    env->state_changed = true;
    env->terminal_cached = false;
    update_observations(env);
} else {
    // Action had no effect: apply invalid action penalty, skip observation recomputation
    reward = INVALID_MOVE_PENALTY;
}
```

### 2. Dynamic Horizon Scaling
Novice policies easily wander into unproductive loops, wasting compute. However, competent policies in extreme-horizon environments need room to maneuver.
Scale the horizon cap with agent competence:
```c
int competency_tier = max(1, env->lifetime_best_milestone - 8);
env->max_episode_ticks = max(BASE_TICKS * competency_tier, env->score / 4);
```
Novice episodes terminate quickly, allowing rapid restarts and diverse opening exploration; veteran policies are afforded thousands of steps to solve deep combinatorial puzzles.

### 3. Fast In-Place PRNG (`rand_r` / xorshift)
Never call global `rand()`, which acquires thread locks and destroys OpenMP parallelism. Maintain an independent 32-bit seed per environment:
```c
static inline uint32_t fast_rand(uint32_t* seed) {
    *seed = (*seed * 1664525u) + 1013904223u;
    return *seed;
}
```

---

## 6. Interactive Raylib Debugging & Human Play

PufferLib environments support seamless visual debugging using Raylib directly within C without altering Python wrappers:

```c
static int human_controls(Env* env) {
    // Only intercept when Left Shift is held
    if (!IsWindowReady() || !IsKeyDown(KEY_LEFT_SHIFT)) {
        return 0; // AI agent controls execution
    }
    if (IsKeyPressed(KEY_UP))    { env->agents[0].actions[0] = 0; return 1; }
    if (IsKeyPressed(KEY_DOWN))  { env->agents[0].actions[0] = 1; return 1; }
    if (IsKeyPressed(KEY_LEFT))  { env->agents[0].actions[0] = 2; return 1; }
    if (IsKeyPressed(KEY_RIGHT)) { env->agents[0].actions[0] = 3; return 1; }
    return -1; // Key waiting
}
```
* **Non-Intrusive**: Running training headlessly incurs zero window overhead.
* **Human-in-the-Loop**: When launching interactive mode (`--render`), holding `Left Shift` overrides model actions with keyboard input, enabling direct human inspection of state dynamics, collision boundaries, and reward feedback.

---

## Summary Checklist for New PufferLib Environments

- [ ] Contiguous `Env` struct with embedded `Agent agents[1]` and `Log log`.
- [ ] Direct observation tensor writing with `obs_t` precision support.
- [ ] Self-contained LCG/xorshift RNG per environment.
- [ ] Scale-invariant progress reward with step penalties and distinct terminal penalties.
- [ ] Reverse scaffolding curriculum support (`scaffolding_ratio`).
- [ ] Strict isolation guard: scaffolding runs excluded from `add_log()` and certificate emission.
- [ ] In-place auto-reset inside `puf_step()` on episode termination.
- [ ] Native `puf_log()` dictionary export for PufferLib Rich TUI dashboards.
