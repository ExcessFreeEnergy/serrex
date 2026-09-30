#ifndef NOYER_H
#define NOYER_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#include "noyer_core.h"
#include "pufferenv.h"
#include "opcodes.h"
#include "invariants.h"
#include "homotopy.h"
#include "engine.h"
#include "rewriter.h"
#include "noyer_archive.h"

#if defined(PLATFORM_DESKTOP)
#include "raylib.h"
#endif

// 40-byte float-packed Log struct adhering to PufferLib ABI
struct Log {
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
};

#if defined(__cplusplus)
static_assert(sizeof(Log) % sizeof(float) == 0, "Log must be float-packed");
#else
_Static_assert(sizeof(Log) % sizeof(float) == 0, "Log must be float-packed");
#endif

typedef struct Client Client;

// Shared global problem descriptor loaded once by the main thread (18,496 bytes)
static ProblemDescriptor GLOBAL_PROBLEM;
static volatile bool GLOBAL_PROBLEM_LOADED = false;
static char ACTIVE_PROBLEM_PATH[256] = "";

// Thread-safe main-thread problem loader
static inline bool load_problem_descriptor(const char* filename) {
    if (!filename || strlen(filename) == 0) return false;
    if (GLOBAL_PROBLEM_LOADED && strncmp(ACTIVE_PROBLEM_PATH, filename, 255) == 0) {
        return true;
    }
    FILE* f = fopen(filename, "rb");
    if (!f) {
        fprintf(stderr, "[Noyer] Failed to open problem file: %s\n", filename);
        return false;
    }
    size_t read_bytes = fread(&GLOBAL_PROBLEM, sizeof(ProblemDescriptor), 1, f);
    fclose(f);
    if (read_bytes != 1) {
        fprintf(stderr, "[Noyer] Corrupt problem descriptor file: %s (expected %zu bytes)\n",
                filename, sizeof(ProblemDescriptor));
        return false;
    }
    strncpy(ACTIVE_PROBLEM_PATH, filename, 255);
    ACTIVE_PROBLEM_PATH[255] = '\0';
    GLOBAL_PROBLEM_LOADED = true;
    printf("[Noyer] Loaded problem descriptor '%s' (Dim %d, Mode %d, Bench %d, Inst %d, %zu bytes)\n",
           filename, (int)GLOBAL_PROBLEM.active_dim, (int)GLOBAL_PROBLEM.loss_mode,
           (int)GLOBAL_PROBLEM.benchmark_id, (int)GLOBAL_PROBLEM.is_instance, sizeof(ProblemDescriptor));
    return true;
}

static inline void init_global_problem_default(int benchmark_id, int dim, int max_steps) {
    if (GLOBAL_PROBLEM_LOADED) return;
    int d = (dim > 0 && dim <= NOYER_DIM && dim % 2 == 0) ? dim : 8;
    memset(&GLOBAL_PROBLEM, 0, sizeof(ProblemDescriptor));
    GLOBAL_PROBLEM.problem_id = benchmark_id + 1;
    GLOBAL_PROBLEM.active_dim = (uint8_t)d;
    GLOBAL_PROBLEM.max_steps = (uint8_t)((max_steps > 0) ? max_steps : 64);
    GLOBAL_PROBLEM.num_opcodes = NUM_OPCODES;
    GLOBAL_PROBLEM.benchmark_id = (uint8_t)benchmark_id;

    mat_identity_f(GLOBAL_PROBLEM.state_a, d);
    mat_identity_f(GLOBAL_PROBLEM.state_b, d);
    mat_identity_f(GLOBAL_PROBLEM.target_mask, d);

    if (benchmark_id == 0) {
        GLOBAL_PROBLEM.transform_type = TRANSFORM_CONJUGACY_PAIR;
        GLOBAL_PROBLEM.loss_mode = LOSS_LIE_SOLVABILITY;
        generate_solvable_isa(GLOBAL_PROBLEM.generators, GLOBAL_PROBLEM.inverse_table, d, TORUS_ALPHA);

        memset(GLOBAL_PROBLEM.state_a, 0, d * d * sizeof(float));
        for (int i = 0; i < d - 1; i++) {
            GLOBAL_PROBLEM.state_a[i * d + (i + 1)] = 1.0f;
        }
        memset(GLOBAL_PROBLEM.state_b, 0, d * d * sizeof(float));
        for (int i = 0; i < d; i++) {
            GLOBAL_PROBLEM.state_b[i * d + i] = (float)(d - 1 - i);
        }
        GLOBAL_PROBLEM.base_norm = frobenius_norm_sq(GLOBAL_PROBLEM.state_a, d) + frobenius_norm_sq(GLOBAL_PROBLEM.state_b, d);
    } else {
        GLOBAL_PROBLEM.transform_type = TRANSFORM_LEFT_MULT;
        GLOBAL_PROBLEM.loss_mode = LOSS_SYMPLECTIC_IDENTITY;
        generate_symplectic_isa(GLOBAL_PROBLEM.generators, GLOBAL_PROBLEM.inverse_table, d, TORUS_ALPHA);

        mat_identity_f(GLOBAL_PROBLEM.state_a, d);
        int n = d / 2;
        memset(GLOBAL_PROBLEM.state_b, 0, d * d * sizeof(float));
        for (int i = 0; i < n; i++) {
            GLOBAL_PROBLEM.state_b[i * d + (i + n)] = 1.0f;
            GLOBAL_PROBLEM.state_b[(i + n) * d + i] = -1.0f;
        }
        mat_identity_f(GLOBAL_PROBLEM.target_mask, d);
        GLOBAL_PROBLEM.base_norm = (float)d;
    }
    GLOBAL_PROBLEM_LOADED = true;
}

// PufferLib Environment Struct for Noyer
struct Env {
    Log log;                     // Required field
    Agent agents[1];             // Canonical PufferLib 5.0 Ocean agent array
    float* observations;         // Direct pointer accessor (points to agents[0].observations)
    float* actions;              // Direct pointer accessor (points to agents[0].actions)
    float* rewards;              // Direct pointer accessor (points to agents[0].rewards)
    float* terminals;            // Direct pointer accessor (points to agents[0].terminals)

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

    // Shared read-only problem descriptor (resides in L2/L3 cache, shared by all envs)
    const ProblemDescriptor* problem;
    float base_norm;

    // Dynamic runtime state matrices
    float mat_a[MAX_COEFFS];
    float mat_b[MAX_COEFFS];

    // Self-paced ADR curriculum
    float lambda;
    float homotopy_step;
    float curriculum_thresh;
    float curriculum_fail;
    int curriculum_window;
    int curriculum_count;
    int curriculum_successes;

    // Shallow replay mixture (anti-catastrophic forgetting)
    float replay_prob;
    float replay_min_lambda;
    float replay_max_lambda;
    float episode_lambda;
    bool is_replay;

    // Scramble and agent tapes (MAX_TAPE_LEN = 256 for deep non-abelian proofs)
    uint8_t scramble_tape[MAX_TAPE_LEN];
    int scramble_len;
    uint8_t agent_tape[MAX_TAPE_LEN];
    int agent_tape_len;
    uint8_t last_winning_tape[MAX_TAPE_LEN];
    int last_winning_tape_len;
    bool was_solved;
    int last_action;

    // Scaffolding curriculum (The g2048.h pattern)
    float scaffolding_ratio;
    bool is_scaffolding;

    // Shared Go-Explore Stepping-Stone Archive (optional, NULL if disabled)
    GoExploreArchive* archive;

    // Reward hyperparameters
    float prev_loss;
    float shaping_weight;
    float step_penalty;
    float solve_threshold;
    float trunc_distance_penalty;
    float trunc_failure_cost;
    float trunc_loss_cap;
    float geo_weight;

    Client* client;
};
typedef struct Env Noyer;

// Zero-cost buffer synchronizer ensuring compatibility between Ocean agents[0] and direct accessors
static inline void sync_agent_buffers(Noyer* env) {
    if (!env) return;
    if (env->observations && !env->agents[0].observations) {
        env->agents[0].observations = env->observations;
    } else if (!env->observations && env->agents[0].observations) {
        env->observations = env->agents[0].observations;
    }
    if (env->actions && !env->agents[0].actions) {
        env->agents[0].actions = env->actions;
    } else if (!env->actions && env->agents[0].actions) {
        env->actions = env->agents[0].actions;
    }
    if (env->rewards && !env->agents[0].rewards) {
        env->agents[0].rewards = env->rewards;
    } else if (!env->rewards && env->agents[0].rewards) {
        env->rewards = env->agents[0].rewards;
    }
    if (env->terminals && !env->agents[0].terminals) {
        env->agents[0].terminals = env->terminals;
    } else if (!env->terminals && env->agents[0].terminals) {
        env->terminals = env->agents[0].terminals;
    }
}

// Fast observation vector update (only writes dynamic matrices and telemetry; target mask is static)
static inline void write_observation(Noyer* env, float current_loss, float loss_delta) {
    if (!env->observations) return;

    int d = env->dim;
    int block_size = NOYER_DIM * NOYER_DIM;

#if defined(__AVX2__)
    if (d == 8) {
        for (int i = 0; i < 8; i++) {
            _mm256_storeu_ps(env->observations + i * 8, _mm256_loadu_ps(env->mat_a + i * 8));
            _mm256_storeu_ps(env->observations + block_size + i * 8, _mm256_loadu_ps(env->mat_b + i * 8));
        }
    } else if (d == 16) {
        for (int i = 0; i < 32; i++) {
            _mm256_storeu_ps(env->observations + i * 8, _mm256_loadu_ps(env->mat_a + i * 8));
            _mm256_storeu_ps(env->observations + block_size + i * 8, _mm256_loadu_ps(env->mat_b + i * 8));
        }
    } else {
        memcpy(env->observations, env->mat_a, d * d * sizeof(float));
        memcpy(env->observations + block_size, env->mat_b, d * d * sizeof(float));
    }
#else
    memcpy(env->observations, env->mat_a, d * d * sizeof(float));
    memcpy(env->observations + block_size, env->mat_b, d * d * sizeof(float));
#endif

    // Telemetry features at fixed offset 3 * block_size (10 floats)
    float* telem = env->observations + 3 * block_size;
    telem[TELEM_LAMBDA]          = env->episode_lambda;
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
    telem[TELEM_CRITICAL_PHASE]  = (env->episode_lambda >= 0.5f) ? 1.0f : 0.0f;

    // Scale-invariant log-ratio candidate lookahead features (15 floats)
    float* cand_deltas = env->observations + 3 * block_size + NUM_TELEMETRY;
    if (env->problem) {
        float cand_a[MAX_COEFFS];
        float cand_b[MAX_COEFFS];
        for (int k = 0; k < NUM_OPCODES; k++) {
            memcpy(cand_a, env->mat_a, d * d * sizeof(float));
            memcpy(cand_b, env->mat_b, d * d * sizeof(float));
            apply_group_action(
                cand_a,
                cand_b,
                env->problem->generators[k],
                env->problem->generators[env->problem->inverse_table[k]],
                d,
                env->transform_type
            );
            float cand_l = compute_total_loss(
                env->loss_mode,
                cand_a,
                cand_b,
                env->problem->target_mask,
                d,
                env->base_norm,
                env->geo_weight,
                env->transform_type
            );
            cand_deltas[k] = compute_log_candidate_delta(current_loss, cand_l);
        }
    } else {
        memset(cand_deltas, 0, NUM_OPCODES * sizeof(float));
    }
}

// Full observation vector writer (zeroes buffer and writes static target mask, called on reset)
static inline void write_observation_full(Noyer* env, float current_loss, float loss_delta) {
    if (!env->observations) return;
    memset(env->observations, 0, OBS_SIZE * sizeof(float));
    int d = env->dim;
    int block_size = NOYER_DIM * NOYER_DIM;
    if (env->problem) {
        memcpy(env->observations + 2 * block_size, env->problem->target_mask, d * d * sizeof(float));
    }
    write_observation(env, current_loss, loss_delta);
}

// Fast instance reset (restores exact coupled problem state or samples Go-Explore stepping stone)
static inline void reset_instance_env(Noyer* env) {
    env->tick = 0; // Decoupled: fresh local exploration budget
    env->episode_return = 0.0f;
    env->last_action = OP_NOOP;
    env->is_replay = false;
    env->episode_lambda = 0.0f;
    env->scramble_len = 0;

    int d = env->dim;
    const ArchiveCell* stone = NULL;

    // Scaffolding check (The g2048.h Pattern)
    env->is_scaffolding = false;
    if (env->scaffolding_ratio > 0.0f) {
        env->rng = (env->rng * 1664525u) + 1013904223u;
        float r_scaff = (float)(env->rng >> 8) / 16777216.0f;
        if (r_scaff < env->scaffolding_ratio) {
            env->is_scaffolding = true;
        }
    }

    if (env->is_scaffolding) {
        // Reverse Scaffolding: start from target ground state and apply m random steps (m in [2, 6])
        if (env->problem && env->transform_type == TRANSFORM_CONJUGACY_PAIR) {
            memcpy(env->mat_a, env->problem->state_a, d * d * sizeof(float));
            memcpy(env->mat_b, env->problem->state_b, d * d * sizeof(float));
        } else {
            mat_identity_f(env->mat_a, d);
            mat_identity_f(env->mat_b, d);
        }
        env->rng = (env->rng * 1664525u) + 1013904223u;
        int m = 2 + (int)((env->rng >> 16) % 5); // 2 to 6 steps
        for (int step = 0; step < m; step++) {
            env->rng = (env->rng * 1664525u) + 1013904223u;
            int act = 1 + (int)((env->rng >> 16) % (NUM_OPCODES - 1));
            apply_group_action(
                env->mat_a,
                env->mat_b,
                env->problem->generators[act],
                env->problem->generators[env->problem->inverse_table[act]],
                env->dim,
                env->transform_type
            );
        }
        env->agent_tape_len = 0;
        env->prev_loss = compute_total_loss(
            env->loss_mode,
            env->mat_a,
            env->mat_b,
            env->problem->target_mask,
            env->dim,
            env->base_norm,
            env->geo_weight,
            env->transform_type
        );
    } else {
        // Check if Go-Explore stepping-stone archive is active and populated
        if (env->archive && env->archive->enabled && env->archive->num_occupied > 0) {
            env->rng = (env->rng * 1664525u) + 1013904223u;
            float r = (float)(env->rng >> 8) / 16777216.0f;
            if (r < env->archive->archive_reset_prob) {
                stone = go_explore_sample_stepping_stone(env->archive, &env->rng);
            }
        }

        if (stone != NULL) {
            // Inherit state and lineage tape from stepping stone
            memcpy(env->mat_a, stone->mat_a, d * d * sizeof(float));
            memcpy(env->mat_b, stone->mat_b, d * d * sizeof(float));
            env->agent_tape_len = (int)stone->tape_len;
            if (stone->tape_len > 0) {
                memcpy(env->agent_tape, stone->tape, stone->tape_len * sizeof(uint8_t));
            }
            env->prev_loss = stone->loss;
        } else {
            // Reset to canonical problem S0
            memcpy(env->mat_a, env->problem->state_a, d * d * sizeof(float));
            memcpy(env->mat_b, env->problem->state_b, d * d * sizeof(float));
            env->agent_tape_len = 0;
            env->prev_loss = compute_total_loss(
                env->loss_mode,
                env->mat_a,
                env->mat_b,
                env->problem->target_mask,
                env->dim,
                env->base_norm,
                env->geo_weight,
                env->transform_type
            );
        }
    }

    sync_agent_buffers(env);
    write_observation_full(env, env->prev_loss, 0.0f);
}

// Reset environment to begin a new episode
static inline void c_reset(Noyer* env) {
    if (env->problem && env->problem->is_instance) {
        reset_instance_env(env);
        return;
    }

    env->tick = 0;
    env->episode_return = 0.0f;
    env->agent_tape_len = 0;
    env->last_action = OP_NOOP;
    env->is_scaffolding = false;

    // Shallow replay mixture (anti-catastrophic forgetting)
    float scramble_lambda = env->lambda;
    env->is_replay = false;
    if (env->replay_prob > 0.0f) {
        env->rng = (env->rng * 1664525u) + 1013904223u;
        float r = (float)(env->rng >> 8) / 16777216.0f;
        if (r < env->replay_prob) {
            env->rng = (env->rng * 1664525u) + 1013904223u;
            float r_sub = (float)(env->rng >> 8) / 16777216.0f;
            scramble_lambda = env->replay_min_lambda + r_sub * (env->replay_max_lambda - env->replay_min_lambda);
            env->is_replay = true;
        }
    }
    env->episode_lambda = scramble_lambda;

    // Generate scramble tape using episode scramble lambda
    env->scramble_len = generate_scramble_tape(
        env->scramble_tape,
        scramble_lambda,
        MAX_SCRAMBLE_STEPS,
        env->problem->inverse_table,
        NUM_OPCODES,
        &env->rng
    );

    // For Benchmark 0 (Lie Solvability), ensure at least one non-Borel generator is present
    if (env->benchmark_id == 0) {
        bool has_non_borel = false;
        for (int i = 0; i < env->scramble_len; i++) {
            uint8_t op = env->scramble_tape[i];
            if (op == 2 || op == 4 || (op >= 5 && op <= 10)) {
                has_non_borel = true;
                break;
            }
        }
        if (!has_non_borel && env->scramble_len > 0) {
            env->scramble_tape[0] = 2; // Force Transv_{10}^+
        }
    }

    // Apply continuous homotopy deformation / discrete word scrambling
    apply_homotopy_scramble(
        env->mat_a,
        env->mat_b,
        env->problem->state_a,
        env->problem->state_b,
        env->scramble_tape,
        env->scramble_len,
        env->benchmark_id,
        env->dim,
        TORUS_ALPHA,
        env->transform_type
    );

    // Initial loss
    env->prev_loss = compute_total_loss(
        env->loss_mode,
        env->mat_a,
        env->mat_b,
        env->problem ? env->problem->target_mask : NULL,
        env->dim,
        env->base_norm,
        env->geo_weight,
        env->transform_type
    );

    // Sync buffer pointers once at reset
    sync_agent_buffers(env);

    // Write full initial observation (including static target mask)
    write_observation_full(env, env->prev_loss, 0.0f);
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
        env->problem->generators[action],
        env->problem->generators[env->problem->inverse_table[action]],
        env->dim,
        env->transform_type
    );

    // Update online peephole tape
    peephole_push(
        env->agent_tape,
        &env->agent_tape_len,
        sizeof(env->agent_tape),
        (uint8_t)action,
        env->problem->inverse_table
    );

    // 1. Evaluate loss and terminal conditions
    float defect_loss = compute_loss(
        env->loss_mode,
        env->mat_a,
        env->mat_b,
        env->problem->target_mask,
        env->dim,
        env->base_norm
    );
    float current_loss = compute_total_loss(
        env->loss_mode,
        env->mat_a,
        env->mat_b,
        env->problem->target_mask,
        env->dim,
        env->base_norm,
        env->geo_weight,
        env->transform_type
    );

    // Hardened IEEE-754 range test
    bool diverged = !(defect_loss >= 0.0f && defect_loss <= 100.0f) || !(current_loss >= 0.0f && current_loss <= 1000.0f);
    bool board_jam = (!diverged) && is_manifold_dilated(env->mat_a, env->dim, env->base_norm);
    bool solved = (!diverged) && (!board_jam) && (defect_loss < env->solve_threshold);

    // Deterministic 1-step lookahead bypass: if any generator hits machine zero in instance solving, take it!
    if (!diverged && !board_jam && !solved && !env->is_scaffolding && env->problem && env->problem->is_instance) {
        float cand_a[MAX_COEFFS];
        float cand_b[MAX_COEFFS];
        int d = env->dim;
        for (int k = 0; k < NUM_OPCODES; k++) {
            memcpy(cand_a, env->mat_a, d * d * sizeof(float));
            memcpy(cand_b, env->mat_b, d * d * sizeof(float));
            apply_group_action(
                cand_a,
                cand_b,
                env->problem->generators[k],
                env->problem->generators[env->problem->inverse_table[k]],
                d,
                env->transform_type
            );
            float cand_defect = compute_loss(
                env->loss_mode,
                cand_a,
                cand_b,
                env->problem->target_mask,
                d,
                env->base_norm
            );
            if (cand_defect < env->solve_threshold) {
                peephole_push(
                    env->agent_tape,
                    &env->agent_tape_len,
                    sizeof(env->agent_tape),
                    (uint8_t)k,
                    env->problem->inverse_table
                );
                solved = true;
                break;
            }
        }
    }

    bool tape_overflow = (env->agent_tape_len >= MAX_TAPE_LEN);
    bool truncated = (!diverged) && (!board_jam) && (!solved) && (env->tick >= env->max_steps || tape_overflow);
    bool terminated = (diverged || board_jam || solved || truncated);

    // Optimistic archive insertion (only legitimate non-scaffolding runs)
    if (!diverged && !board_jam && !env->is_scaffolding && env->archive && env->archive->enabled && env->problem && env->problem->is_instance) {
        go_explore_try_insert(
            env->archive,
            env->mat_a,
            env->mat_b,
            defect_loss,
            env->agent_tape,
            (uint16_t)env->agent_tape_len,
            env->dim,
            (uint32_t)env->tick
        );
    }

    float loss_delta = diverged ? 0.0f : (env->prev_loss - current_loss);

    // 2. Compute step reward and terminal adjustments
    float step_rew = 0.0f;
    if (diverged) {
        step_rew = -10.0f;
        env->terminals[0] = 1.0f;
    } else if (board_jam) {
        step_rew = BOARD_JAM_PENALTY;
        env->terminals[0] = 1.0f;
    } else {
        step_rew = compute_log_ratio_reward(env->prev_loss, current_loss, env->step_penalty);
        if (solved) {
            step_rew += 100.0f; // Terminal solve jackpot
            env->terminals[0] = 1.0f;
        } else if (truncated) {
            float capped_loss = (current_loss > env->trunc_loss_cap) ? env->trunc_loss_cap : current_loss;
            step_rew -= (env->trunc_distance_penalty * capped_loss + env->trunc_failure_cost);
            env->terminals[0] = 1.0f;
        } else {
            env->terminals[0] = 0.0f;
        }
    }

    env->rewards[0] = step_rew;
    env->episode_return += step_rew;

    // 3. Unified terminal handling, logging, and auto-reset
    if (terminated) {
        // Scaffolding Guard (g2048.h): Scaffolding runs will distort stats, so skip logging problem success
        if (!env->is_scaffolding) {
            env->log.score += (solved ? 1.0f : 0.0f);
            env->log.episode_return += env->episode_return;
            env->log.episode_length += (float)env->tick;
            env->log.perf += (solved ? 1.0f : 0.0f) * (1.0f - (float)env->tick / (float)env->max_steps);
            env->log.lambda_param += env->episode_lambda;
            env->log.obstruction_norm += diverged ? 100.0f : current_loss;
            env->log.success_rate += (solved ? 1.0f : 0.0f);
            if (env->episode_lambda >= 0.5f && !solved) {
                env->log.critical_phase_hit += 1.0f;
            }
            env->log.steps_saved += (float)(env->max_steps - env->tick);
            env->log.n += 1.0f;
        }

        if (!env->is_replay && !env->is_scaffolding) {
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
        }

        // CRITICAL GUARD: Only legitimate non-scaffolding solves can certify!
        if (solved && !env->is_scaffolding) {
            env->was_solved = true;
            env->last_winning_tape_len = env->agent_tape_len;
            if (env->agent_tape_len > 0) {
                memcpy(env->last_winning_tape, env->agent_tape, env->agent_tape_len * sizeof(uint8_t));
            }
        } else {
            env->was_solved = false;
        }

        c_reset(env);
    } else {
        env->was_solved = false;
        env->prev_loss = current_loss;
        // 4. Write observation for running episode
        write_observation(env, env->prev_loss, loss_delta);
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

    DrawText("PROJECT NOYER - HOMOTOPY LIE ENGINE", 30, 20, 24, (Color){0, 230, 255, 255});

    char buf[128];
    snprintf(buf, sizeof(buf), "Benchmark: %s (Dim %d) | Step: %d/%d | Lambda: %.2f",
             env->benchmark_id == 0 ? "Lie Solvability SL(d)" : "Symplectic Sp(2n)",
             env->dim, env->tick, env->max_steps, env->lambda);
    DrawText(buf, 30, 55, 18, (Color){200, 220, 240, 255});

    snprintf(buf, sizeof(buf), "Current Loss: %.6f | Return: %.2f | Scramble K: %d",
             env->prev_loss, env->episode_return, env->scramble_len);
    DrawText(buf, 30, 80, 18, (Color){180, 240, 180, 255});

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

    int bar_x = 750;
    int bar_y = 120;
    int bar_w = 450;
    int bar_h = 24;
    DrawText("Homotopy Parameter (Lambda)", bar_x, bar_y - 22, 16, (Color){255, 215, 0, 255});
    DrawRectangle(bar_x, bar_y, bar_w, bar_h, (Color){40, 40, 50, 255});
    DrawRectangle(bar_x, bar_y, (int)((float)bar_w * env->lambda), bar_h, (Color){255, 165, 0, 255});
    DrawRectangleLines(bar_x, bar_y, bar_w, bar_h, RAYWHITE);

    int crit_x = bar_x + bar_w / 2;
    DrawLine(crit_x, bar_y - 4, crit_x, bar_y + bar_h + 4, RED);
    DrawText("Critical Phase (Lambda*)", crit_x - 70, bar_y + bar_h + 8, 14, RED);

    int leg_y = bar_y + 80;
    DrawText("Controls: Hold LEFT SHIFT + [0-9, A-E] to inject action manually", bar_x, leg_y, 14, (Color){150, 180, 210, 255});
    DrawText("0: NOOP | 1-4: Shears | 5-8: Swaps/Perms | 9-10: Rot/Braid | 11-14: Torus/Pairs", bar_x, leg_y + 22, 13, (Color){130, 160, 190, 255});

    EndDrawing();
#else
    (void)env;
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
    env->max_steps = (max_steps > 0) ? max_steps : 64;
    env->num_agents = 1;
    env->lambda = lambda_init;
    env->homotopy_step = 0.05f;
    env->curriculum_thresh = 0.85f;
    env->curriculum_fail = 0.30f;
    env->curriculum_window = 128;
    env->curriculum_count = 0;
    env->curriculum_successes = 0;
    env->replay_prob = 0.20f;
    env->replay_min_lambda = 0.10f;
    env->replay_max_lambda = 0.40f;
    env->episode_lambda = lambda_init;
    env->is_replay = false;
    env->step_penalty = (step_penalty > 0.0f) ? step_penalty : 0.01f;
    env->shaping_weight = (shaping_weight > 0.0f) ? shaping_weight : DEFAULT_SHAPING_WEIGHT;
    env->solve_threshold = DEFAULT_SOLVE_THRESHOLD;
    env->trunc_distance_penalty = DEFAULT_TRUNC_DISTANCE_PENALTY;
    env->trunc_failure_cost = DEFAULT_TRUNC_FAILURE_COST;
    env->trunc_loss_cap = DEFAULT_TRUNC_LOSS_CAP;
    env->geo_weight = DEFAULT_GEO_WEIGHT;
    env->scaffolding_ratio = 0.0f;
    env->is_scaffolding = false;
    env->client = NULL;
    env->archive = NULL;
    memset(&env->log, 0, sizeof(Log));

    if (!GLOBAL_PROBLEM_LOADED) {
        init_global_problem_default(benchmark, dim, max_steps);
    }
    env->problem = &GLOBAL_PROBLEM;
    env->benchmark_id = env->problem->benchmark_id;
    env->dim = env->problem->active_dim;
    env->transform_type = (TransformType)env->problem->transform_type;
    env->loss_mode = (LossMode)env->problem->loss_mode;
    int default_max = (max_steps > 0) ? max_steps : 64;
    env->max_steps = (env->problem->max_steps > 0) ? env->problem->max_steps : default_max;
    env->base_norm = env->problem->base_norm;
    sync_agent_buffers(env);
}

// Canonical PufferLib 5.0 C Environment Interface
static inline void puf_init(Env* env, Dict* kwargs) {
    DictItem* prob_item = dict_get_unsafe(kwargs, "problem_file");
    if (prob_item && prob_item->ptr) {
        load_problem_descriptor((const char*)prob_item->ptr);
    }

    int benchmark = (int)dict_get_default(kwargs, "benchmark", 0.0);
    int dim = (int)dict_get_default(kwargs, "dim", 8.0);
    int max_steps = (int)dict_get_default(kwargs, "max_steps", 64.0);
    float lambda_init = (float)dict_get_default(kwargs, "lambda", 0.0);
    float step_penalty = (float)dict_get_default(kwargs, "step_penalty", 0.01);
    float shaping_weight = (float)dict_get_default(kwargs, "shaping_weight", DEFAULT_SHAPING_WEIGHT);
    float trunc_loss_cap = (float)dict_get_default(kwargs, "trunc_loss_cap", DEFAULT_TRUNC_LOSS_CAP);
    float curriculum_thresh = (float)dict_get_default(kwargs, "curriculum_thresh", 0.85);
    float curriculum_fail = (float)dict_get_default(kwargs, "curriculum_fail", 0.30);
    int curriculum_window = (int)dict_get_default(kwargs, "curriculum_window", 128.0);
    float replay_prob = (float)dict_get_default(kwargs, "replay_prob", 0.20);
    float replay_min_lambda = (float)dict_get_default(kwargs, "replay_min_lambda", 0.10);
    float replay_max_lambda = (float)dict_get_default(kwargs, "replay_max_lambda", 0.40);
    float scaffolding_ratio = (float)dict_get_default(kwargs, "scaffolding_ratio", 0.0);

    init_noyer_env(env, benchmark, dim, max_steps, lambda_init, step_penalty, shaping_weight);
    env->trunc_loss_cap = trunc_loss_cap;
    env->curriculum_thresh = curriculum_thresh;
    env->curriculum_fail = curriculum_fail;
    env->curriculum_window = curriculum_window;
    env->replay_prob = replay_prob;
    env->replay_min_lambda = replay_min_lambda;
    env->replay_max_lambda = replay_max_lambda;
    env->scaffolding_ratio = scaffolding_ratio;
}

static inline void puf_reset(Env* env) {
    c_reset(env);
}

static inline void puf_step(Env* env) {
    c_step(env);
}

static inline void puf_render(Env* env) {
    c_render(env);
}

static inline void puf_close(Env* env) {
    c_close(env);
}

static inline void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "lambda_param", log->lambda_param);
    dict_set(out, "obstruction_norm", log->obstruction_norm);
    dict_set(out, "success_rate", log->success_rate);
    dict_set(out, "critical_phase_hit", log->critical_phase_hit);
    dict_set(out, "steps_saved", log->steps_saved);
    dict_set(out, "n", log->n);
}

#endif // NOYER_H
