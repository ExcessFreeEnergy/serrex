#ifndef PUFFER_OCEAN_NOYER_H
#define PUFFER_OCEAN_NOYER_H

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdbool.h>
#include <math.h>

#if __has_include("noyer_core.h")
#include "noyer_core.h"
#include "opcodes.h"
#include "invariants.h"
#include "homotopy.h"
#include "engine.h"
#include "rewriter.h"
#else
#include "../../include/noyer.h"
#include "../../include/opcodes.h"
#include "../../include/invariants.h"
#include "../../include/homotopy.h"
#include "../../include/engine.h"
#include "../../include/rewriter.h"
#endif

#if defined(PLATFORM_DESKTOP)
#include "raylib.h"
#endif

// 40-byte float-packed Log struct adhering to PufferLib ABI
typedef struct {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    float lambda_param;
    float obstruction_norm;
    float success_rate;
    float critical_phase_hit;
    float steps_saved;
    float n; // Required as the last field!
} Log;

#if defined(__cplusplus)
static_assert(sizeof(Log) % sizeof(float) == 0, "Log must be float-packed");
#else
_Static_assert(sizeof(Log) % sizeof(float) == 0, "Log must be float-packed");
#endif

typedef struct Client Client;

// PufferLib Environment Struct for Noyer
typedef struct {
    Log log;                     // Required field
    float* observations;         // Required field (OBS_SIZE floats)
    float* actions;              // Required field (1 float holding opcode)
    float* rewards;              // Required field (1 float)
    float* terminals;            // Required field (1 float)

    int num_agents;
    unsigned int rng;
    int tick;
    int max_steps;
    float episode_return;

    // Benchmark configuration
    int benchmark_id;            // 0: Lie Solvability, 1: Symplectic Recovery
    int dim;                     // Matrix dimension d
    TransformType transform_type;
    LossMode loss_mode;

    // Ground state canonical matrices
    float canonical_a[MAX_COEFFS];
    float canonical_b[MAX_COEFFS];
    float target_mask[MAX_COEFFS];
    float base_norm;

    // Dynamic runtime state matrices
    float mat_a[MAX_COEFFS];
    float mat_b[MAX_COEFFS];

    // Discrete action generator matrices & inverse table
    float generators[NUM_OPCODES][MAX_COEFFS];
    uint8_t inv_table[NUM_OPCODES];

    // Self-paced ADR curriculum
    float lambda;
    float homotopy_step;
    float curriculum_thresh;
    float curriculum_fail;
    int curriculum_window;
    int curriculum_count;
    int curriculum_successes;

    // Scramble and agent tapes
    uint8_t scramble_tape[64];
    int scramble_len;
    uint8_t agent_tape[64];
    int agent_tape_len;
    int last_action;

    // Reward hyperparameters
    float prev_loss;
    float initial_loss; // Initial loss L_0 for truncation shaping neutralization
    float shaping_weight;
    float step_penalty;
    float solve_threshold;

    Client* client;
} Noyer;

// Helper to write observation vector with AVX 32-byte alignment
static inline void write_observation(Noyer* env, float current_loss, float loss_delta) {
    if (!env->observations) return;

    // Zero out full observation buffer (including padding)
    memset(env->observations, 0, OBS_SIZE * sizeof(float));

    int d = env->dim;
    int block_size = NOYER_DIM * NOYER_DIM;

    // 1. Matrix A / S (up to d * d floats)
    memcpy(env->observations, env->mat_a, d * d * sizeof(float));

    // 2. Matrix B / Target (up to d * d floats)
    memcpy(env->observations + block_size, env->mat_b, d * d * sizeof(float));

    // 3. Target Mask / Canonical (up to d * d floats)
    memcpy(env->observations + 2 * block_size, env->target_mask, d * d * sizeof(float));

    // 4. Telemetry features at fixed offset 3 * block_size (10 floats)
    float* telem = env->observations + 3 * block_size;
    telem[TELEM_LAMBDA]          = env->lambda;
    telem[TELEM_DIM_RATIO]       = (float)env->dim / (float)NOYER_DIM;
    telem[TELEM_STEP_RATIO]      = (float)env->tick / (float)env->max_steps;
    telem[TELEM_REMAINING_RATIO] = (float)(env->max_steps - env->tick) / (float)env->max_steps;
    telem[TELEM_TAPE_RATIO]      = (float)env->agent_tape_len / (float)MAX_SCRAMBLE_STEPS;
    telem[TELEM_CURRENT_LOSS]    = current_loss;
    telem[TELEM_LOSS_DELTA]      = loss_delta;
    telem[TELEM_SUCCESS_RATE]    = (env->curriculum_count > 0)
        ? ((float)env->curriculum_successes / (float)env->curriculum_count)
        : 0.0f;
    telem[TELEM_LAST_ACTION]     = (float)env->last_action / (float)NUM_OPCODES;
    telem[TELEM_CRITICAL_PHASE]  = (env->lambda >= 0.5f) ? 1.0f : 0.0f;
}

// Reset environment to begin a new episode
static inline void c_reset(Noyer* env) {
    env->tick = 0;
    env->episode_return = 0.0f;
    env->agent_tape_len = 0;
    env->last_action = OP_NOOP;

    // Generate scramble tape using per-env lambda
    env->scramble_len = generate_scramble_tape(
        env->scramble_tape,
        env->lambda,
        MAX_SCRAMBLE_STEPS,
        env->inv_table,
        NUM_OPCODES,
        &env->rng
    );

    // For Benchmark 0 (Lie Solvability), ensure at least one non-Borel generator is present
    // so that initial loss L_0 >= 0.1f is strictly guaranteed (no free OP_NOOP jackpots)
    if (env->benchmark_id == 0) {
        bool has_non_borel = false;
        for (int i = 0; i < env->scramble_len; i++) {
            uint8_t op = env->scramble_tape[i];
            // Non-Borel: OP_2, OP_4, OP_5..OP_10
            if (op == 2 || op == 4 || (op >= 5 && op <= 10)) {
                has_non_borel = true;
                break;
            }
        }
        if (!has_non_borel && env->scramble_len > 0) {
            env->scramble_tape[0] = 2; // Force Transv_{10}^+ (lower unipotent transvection)
        }
    }

    // Apply continuous homotopy deformation / discrete word scrambling
    apply_homotopy_scramble(
        env->mat_a,
        env->mat_b,
        env->canonical_a,
        env->canonical_b,
        env->scramble_tape,
        env->scramble_len,
        env->benchmark_id,
        env->dim,
        TORUS_ALPHA,
        env->transform_type
    );

    // Initial loss
    env->prev_loss = compute_loss(
        env->loss_mode,
        env->mat_a,
        env->mat_b,
        env->target_mask,
        env->dim,
        env->base_norm
    );

    // Save initial loss L_0 for potential shaping truncation neutralization
    env->initial_loss = env->prev_loss;

    // Write initial observation
    write_observation(env, env->prev_loss, 0.0f);
}

// Environment step execution
static inline void c_step(Noyer* env) {
    env->tick++;

    // Read action from policy
    int action = (int)env->actions[0];
    if (action < 0 || action >= NUM_OPCODES) {
        action = OP_NOOP;
    }
    env->last_action = action;

    // Apply Lie group transformation
    apply_group_action(
        env->mat_a,
        env->mat_b,
        env->generators[action],
        env->generators[env->inv_table[action]],
        env->dim,
        env->transform_type
    );

    // Update online peephole tape
    peephole_push(
        env->agent_tape,
        &env->agent_tape_len,
        sizeof(env->agent_tape),
        (uint8_t)action,
        env->inv_table
    );

    // Evaluate new loss
    float current_loss = compute_loss(
        env->loss_mode,
        env->mat_a,
        env->mat_b,
        env->target_mask,
        env->dim,
        env->base_norm
    );

    // Divergence guard (Fibonacci growth / Arnold cat map overflow protection)
    if (current_loss > 100.0f || isnan(current_loss) || isinf(current_loss)) {
        float step_rew = -10.0f;
        env->rewards[0] = step_rew;
        env->episode_return += step_rew;
        env->terminals[0] = 1.0f;
        env->log.episode_length += env->tick;
        env->log.episode_return += env->episode_return;
        env->log.n += 1.0f;
        c_reset(env);
        env->prev_loss = compute_loss(env->loss_mode, env->mat_a, env->mat_b, env->target_mask, env->dim, env->base_norm);
        return;
    }

    float loss_delta = env->prev_loss - current_loss;

    // Undiscounted step reward: R = alpha * (L_t - L_{t+1}) - c_step
    float step_rew = env->shaping_weight * loss_delta - env->step_penalty;

    bool solved = (current_loss < env->solve_threshold);
    bool truncated = (env->tick >= env->max_steps);
    bool terminated = (solved || truncated);

    if (solved) {
        step_rew += 100.0f; // Terminal solve jackpot
        env->terminals[0] = 1.0f;
    } else if (truncated) {
        // Neutralize unearned potential shaping on truncation:
        // Strip out alpha * (L_0 - L_T) so the net trajectory sum telescopes to:
        // sum_{t=0}^{T-1} R_t = -T * c_{step} = -32 * 0.01 = -0.32 < 0.
        // Prevents policy from harvesting positive returns on stalled partial reductions!
        step_rew -= env->shaping_weight * (env->initial_loss - current_loss);
        env->terminals[0] = 1.0f;
    } else {
        env->terminals[0] = 0.0f;
    }

    env->rewards[0] = step_rew;
    env->episode_return += step_rew;

    if (terminated) {
        // Log telemetry
        env->log.score += (solved ? 1.0f : 0.0f);
        env->log.episode_return += env->episode_return;
        env->log.episode_length += env->tick;
        env->log.perf += (env->episode_return > 0.0f ? env->episode_return / 100.0f : 0.0f);
        env->log.lambda_param += env->lambda;
        env->log.obstruction_norm += current_loss;
        env->log.success_rate += (solved ? 1.0f : 0.0f);
        if (env->lambda >= 0.5f && !solved) {
            env->log.critical_phase_hit += 1.0f;
        }
        env->log.steps_saved += (float)(env->max_steps - env->tick);
        env->log.n += 1.0f;

        // Update self-paced ADR curriculum
        update_adr_curriculum(
            &env->lambda,
            &env->curriculum_count,
            &env->curriculum_successes,
            solved,
            env->curriculum_window,
            env->curriculum_thresh,
            env->curriculum_fail,
            env->homotopy_step
        );

        // Auto-reset on termination (PufferLib standard)
        c_reset(env);
        // Explicitly re-anchor prev_loss to eliminate phantom negative rewards on step 0
        env->prev_loss = compute_loss(
            env->loss_mode,
            env->mat_a,
            env->mat_b,
            env->target_mask,
            env->dim,
            env->base_norm
        );
    } else {
        env->prev_loss = current_loss;
        write_observation(env, current_loss, loss_delta);
    }
}

// Interactive Raylib Renderer
struct Client {
    int screen_width;
    int screen_height;
};

static inline void c_render(Noyer* env) {
#if defined(PLATFORM_DESKTOP)
    if (!IsWindowReady()) {
        InitWindow(1280, 720, "Project Noyer: Homotopy Lie Engine");
        SetTargetFPS(60);
    }

    if (IsKeyDown(KEY_ESCAPE)) {
        CloseWindow();
        exit(0);
    }

    // Manual intervention: Left Shift + 0-9/A-E to execute action
    if (IsKeyDown(KEY_LEFT_SHIFT)) {
        for (int k = 0; k < 10 && k < NUM_OPCODES; k++) {
            if (IsKeyPressed(KEY_ZERO + k)) {
                env->actions[0] = (float)k;
                c_step(env);
                break;
            }
        }
        if (IsKeyPressed(KEY_A) && NUM_OPCODES > 10) { env->actions[0] = 10.0f; c_step(env); }
        if (IsKeyPressed(KEY_B) && NUM_OPCODES > 11) { env->actions[0] = 11.0f; c_step(env); }
        if (IsKeyPressed(KEY_C) && NUM_OPCODES > 12) { env->actions[0] = 12.0f; c_step(env); }
        if (IsKeyPressed(KEY_D) && NUM_OPCODES > 13) { env->actions[0] = 13.0f; c_step(env); }
        if (IsKeyPressed(KEY_E) && NUM_OPCODES > 14) { env->actions[0] = 14.0f; c_step(env); }
    }

    BeginDrawing();
    ClearBackground((Color){10, 14, 23, 255});

    // Draw Title & Benchmark Info
    DrawText("PROJECT NOYER - HOMOTOPY LIE ENGINE", 30, 20, 24, (Color){0, 230, 255, 255});

    char buf[128];
    snprintf(buf, sizeof(buf), "Benchmark: %s (Dim %d) | Step: %d/%d | Lambda: %.2f",
             env->benchmark_id == 0 ? "Lie Solvability SL(d)" : "Symplectic Sp(2n)",
             env->dim, env->tick, env->max_steps, env->lambda);
    DrawText(buf, 30, 55, 18, (Color){200, 220, 240, 255});

    snprintf(buf, sizeof(buf), "Current Loss: %.6f | Return: %.2f | Scramble K: %d",
             env->prev_loss, env->episode_return, env->scramble_len);
    DrawText(buf, 30, 80, 18, (Color){180, 240, 180, 255});

    // Draw Heatmap of Mat A
    int cell_size = (env->dim <= 8) ? 36 : 18;
    int start_x = 40;
    int start_y = 120;
    DrawText(env->benchmark_id == 0 ? "Matrix A (Current)" : "Matrix S (Current)", start_x, start_y - 20, 16, RAYWHITE);

    for (int i = 0; i < env->dim; i++) {
        for (int j = 0; j < env->dim; j++) {
            float val = env->mat_a[i * env->dim + j];
            Color c;
            if (fabsf(val) < 1e-4f) {
                c = (Color){20, 30, 45, 255};
            } else if (val > 0.0f) {
                int intensity = (int)fminf(255.0f, val * 80.0f + 50.0f);
                c = (Color){0, (unsigned char)intensity, (unsigned char)intensity, 255};
            } else {
                int intensity = (int)fminf(255.0f, -val * 80.0f + 50.0f);
                c = (Color){(unsigned char)intensity, 30, 60, 255};
            }
            DrawRectangle(start_x + j * cell_size, start_y + i * cell_size, cell_size - 1, cell_size - 1, c);
        }
    }

    // Draw Heatmap of Mat B
    int b_start_x = start_x + env->dim * cell_size + 40;
    DrawText(env->benchmark_id == 0 ? "Matrix B (Current)" : "Target I (Ground State)", b_start_x, start_y - 20, 16, RAYWHITE);
    for (int i = 0; i < env->dim; i++) {
        for (int j = 0; j < env->dim; j++) {
            float val = env->mat_b[i * env->dim + j];
            Color c;
            if (fabsf(val) < 1e-4f) {
                c = (Color){20, 30, 45, 255};
            } else if (val > 0.0f) {
                int intensity = (int)fminf(255.0f, val * 80.0f + 50.0f);
                c = (Color){0, (unsigned char)intensity, (unsigned char)intensity, 255};
            } else {
                int intensity = (int)fminf(255.0f, -val * 80.0f + 50.0f);
                c = (Color){(unsigned char)intensity, 30, 60, 255};
            }
            DrawRectangle(b_start_x + j * cell_size, start_y + i * cell_size, cell_size - 1, cell_size - 1, c);
        }
    }

    // Draw Lambda Progress Radar Meter
    int bar_x = 750;
    int bar_y = 120;
    int bar_w = 450;
    int bar_h = 24;
    DrawText("Homotopy Parameter (Lambda)", bar_x, bar_y - 22, 16, (Color){255, 215, 0, 255});
    DrawRectangle(bar_x, bar_y, bar_w, bar_h, (Color){40, 40, 50, 255});
    DrawRectangle(bar_x, bar_y, (int)((float)bar_w * env->lambda), bar_h, (Color){255, 165, 0, 255});
    DrawRectangleLines(bar_x, bar_y, bar_w, bar_h, RAYWHITE);

    // Draw Critical Phase Boundary Line at lambda = 0.5
    int crit_x = bar_x + bar_w / 2;
    DrawLine(crit_x, bar_y - 4, crit_x, bar_y + bar_h + 4, RED);
    DrawText("Critical Phase (Lambda*)", crit_x - 70, bar_y + bar_h + 8, 14, RED);

    // Draw Manual Controls Legend
    int leg_y = bar_y + 80;
    DrawText("Controls: Hold LEFT SHIFT + [0-9, A-E] to inject action manually", bar_x, leg_y, 14, (Color){150, 180, 210, 255});
    DrawText("0: NOOP | 1-4: Shears | 5-8: Swaps/Perms | 9-10: Rot/Braid | 11-14: Torus/Pairs", bar_x, leg_y + 22, 13, (Color){130, 160, 190, 255});

    EndDrawing();
#endif
}

static inline void c_close(Noyer* env) {
#if defined(PLATFORM_DESKTOP)
    if (IsWindowReady()) {
        CloseWindow();
    }
#endif
    if (env->client) {
        free(env->client);
        env->client = NULL;
    }
}

// Initializer helper called from my_init or standalone setup
static inline void init_noyer_env(Noyer* env, int benchmark, int dim, int max_steps, float lambda_init, float step_penalty, float shaping_weight) {
    env->benchmark_id = benchmark;
    env->dim = (dim > 0 && dim <= NOYER_DIM && dim % 2 == 0) ? dim : NOYER_DIM;
    env->max_steps = (max_steps > 0) ? max_steps : 32;
    env->num_agents = 1;
    env->lambda = lambda_init;
    env->homotopy_step = 0.05f;
    env->curriculum_thresh = 0.80f;
    env->curriculum_fail = 0.30f;
    env->curriculum_window = 64;
    env->curriculum_count = 0;
    env->curriculum_successes = 0;
    env->step_penalty = (step_penalty > 0.0f) ? step_penalty : 0.01f;
    env->shaping_weight = (shaping_weight > 0.0f) ? shaping_weight : 1.0f;
    env->solve_threshold = DEFAULT_SOLVE_THRESHOLD;
    env->client = NULL;
    memset(&env->log, 0, sizeof(Log));

    int d = env->dim;
    mat_identity_f(env->canonical_a, d);
    mat_identity_f(env->canonical_b, d);
    mat_identity_f(env->target_mask, d);

    if (env->benchmark_id == 0) {
        // Benchmark 1: Lie Solvability in SL(d)
        env->transform_type = TRANSFORM_CONJUGACY_PAIR;
        env->loss_mode = LOSS_LIE_SOLVABILITY;
        generate_solvable_isa(env->generators, env->inv_table, d, TORUS_ALPHA);

        // Ground state (A0, B0) in real upper-triangular solvable form with [B0, A0] = A0
        // Standard nilpotent shift block for A0:
        memset(env->canonical_a, 0, d * d * sizeof(float));
        for (int i = 0; i < d - 1; i++) {
            env->canonical_a[i * d + (i + 1)] = 1.0f;
        }
        // Diagonal matrix for B0: diag(d-1, d-2, ..., 1, 0)
        memset(env->canonical_b, 0, d * d * sizeof(float));
        for (int i = 0; i < d; i++) {
            env->canonical_b[i * d + i] = (float)(d - 1 - i);
        }

        env->base_norm = frobenius_norm_sq(env->canonical_a, d) + frobenius_norm_sq(env->canonical_b, d);
    } else {
        // Benchmark 2: Symplectic Invariant Recovery Sp(2n, R)
        env->transform_type = TRANSFORM_LEFT_MULT;
        env->loss_mode = LOSS_SYMPLECTIC_IDENTITY;
        generate_symplectic_isa(env->generators, env->inv_table, d, TORUS_ALPHA);

        // Ground state: Identity matrix S0 = I_d
        mat_identity_f(env->canonical_a, d);
        // Canonical B holds the standard symplectic matrix J for defect checking
        int n = d / 2;
        memset(env->canonical_b, 0, d * d * sizeof(float));
        for (int i = 0; i < n; i++) {
            env->canonical_b[i * d + (i + n)] = 1.0f;
            env->canonical_b[(i + n) * d + i] = -1.0f;
        }
        mat_identity_f(env->target_mask, d);
        env->base_norm = (float)d;
    }
}

#endif // PUFFER_OCEAN_NOYER_H
