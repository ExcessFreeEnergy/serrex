#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#include "noyer_vec.h"
#include "noyer.h"
#include "noyer_archive.h"
#include "opcodes.h"
#include "invariants.h"
#include "homotopy.h"
#include "engine.h"
#include "rewriter.h"

struct NoyerVec {
    int num_envs;
    int num_threads;
    int dim;
    int obs_size;
    Noyer* envs;
    float* obs_buf;       // [num_envs * obs_size]
    float* act_buf;       // [num_envs]
    float* rew_buf;       // [num_envs]
    float* term_buf;      // [num_envs]
    uint8_t* win_buf;     // [num_envs]
    uint8_t* win_tapes;   // [num_envs * MAX_TAPE_LEN]
    int* win_tape_lens;   // [num_envs]
    float min_loss;
    float avg_loss;
    GoExploreArchive archive;
};

NoyerVec* noyer_vec_create_ex(
    int num_envs,
    const char* bin_path,
    int num_threads,
    bool enable_archive,
    float archive_reset_prob
) {
    if (num_envs <= 0) num_envs = 1024;
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    } else {
        num_threads = omp_get_max_threads();
    }

    // Load problem descriptor into shared memory if path provided
    if (bin_path && strlen(bin_path) > 0) {
        if (!load_problem_descriptor(bin_path)) {
            fprintf(stderr, "[NoyerVec] Error loading problem descriptor: %s\n", bin_path);
            return NULL;
        }
    }

    int dim = GLOBAL_PROBLEM_LOADED ? GLOBAL_PROBLEM.active_dim : 8;
    if (dim > 16) {
        fprintf(stderr, "[NoyerVec] C backend canceled: dimension %d > 16. Anything with d > 16 must run on GPU using CUDA backend.\n", dim);
        return NULL;
    }
    int obs_size = OBS_SIZE;

    NoyerVec* vec = (NoyerVec*)calloc(1, sizeof(NoyerVec));
    if (!vec) return NULL;

    vec->num_envs = num_envs;
    vec->num_threads = num_threads;
    vec->dim = dim;
    vec->obs_size = obs_size;
    vec->min_loss = 1.0f;
    vec->avg_loss = 1.0f;

    // Allocate 32-byte aligned contiguous flat buffers
    vec->envs = (Noyer*)calloc(num_envs, sizeof(Noyer));
    vec->obs_buf = (float*)aligned_alloc(32, (size_t)num_envs * obs_size * sizeof(float));
    vec->act_buf = (float*)calloc(num_envs, sizeof(float));
    vec->rew_buf = (float*)calloc(num_envs, sizeof(float));
    vec->term_buf = (float*)calloc(num_envs, sizeof(float));
    vec->win_buf = (uint8_t*)calloc(num_envs, sizeof(uint8_t));
    vec->win_tapes = (uint8_t*)calloc((size_t)num_envs * MAX_TAPE_LEN, sizeof(uint8_t));
    vec->win_tape_lens = (int*)calloc(num_envs, sizeof(int));

    memset(vec->obs_buf, 0, (size_t)num_envs * obs_size * sizeof(float));

    int benchmark_id = GLOBAL_PROBLEM_LOADED ? (int)GLOBAL_PROBLEM.benchmark_id : 0;
    int max_steps = GLOBAL_PROBLEM_LOADED ? (int)GLOBAL_PROBLEM.max_steps : 64;

    // Calculate initial canonical loss to initialize Go-Explore defect bins
    float init_loss = 1.0f;
    if (GLOBAL_PROBLEM_LOADED) {
        init_loss = compute_loss(
            GLOBAL_PROBLEM.loss_mode,
            GLOBAL_PROBLEM.state_a,
            GLOBAL_PROBLEM.state_b,
            GLOBAL_PROBLEM.target_mask,
            GLOBAL_PROBLEM.active_dim,
            GLOBAL_PROBLEM.base_norm
        );
    }
    go_explore_archive_init(&vec->archive, init_loss, archive_reset_prob, enable_archive);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < num_envs; i++) {
        Noyer* env = &vec->envs[i];
        env->agents[0].observations = vec->obs_buf + (size_t)i * obs_size;
        env->agents[0].actions = vec->act_buf + i;
        env->agents[0].rewards = vec->rew_buf + i;
        env->agents[0].terminals = vec->term_buf + i;
        env->agents[0].action_mask = NULL;
        env->agents[0].policy = 0;

        env->observations = env->agents[0].observations;
        env->actions = env->agents[0].actions;
        env->rewards = env->agents[0].rewards;
        env->terminals = env->agents[0].terminals;
        env->rng = (unsigned int)(1337 + i * 31);

        init_noyer_env(env, benchmark_id, dim, max_steps, 0.0f, 0.005f, 2.0f);
        env->archive = &vec->archive;

        c_reset(env);
    }

    return vec;
}

NoyerVec* noyer_vec_create(int num_envs, const char* bin_path, int num_threads) {
    return noyer_vec_create_ex(num_envs, bin_path, num_threads, true, 0.80f);
}

void noyer_vec_reset(NoyerVec* vec) {
    if (!vec) return;
    memset(vec->win_buf, 0, vec->num_envs * sizeof(uint8_t));
    memset(vec->win_tape_lens, 0, vec->num_envs * sizeof(int));

    double sum_loss = 0.0;
    float min_loss = 1e9f;
    int legit_count = 0;

    #pragma omp parallel for schedule(static) reduction(+:sum_loss) reduction(min:min_loss) reduction(+:legit_count)
    for (int i = 0; i < vec->num_envs; i++) {
        c_reset(&vec->envs[i]);
        if (!vec->envs[i].is_scaffolding) {
            float l = vec->envs[i].prev_loss;
            sum_loss += (double)l;
            if (l < min_loss) min_loss = l;
            legit_count++;
        }
    }

    vec->min_loss = (legit_count > 0) ? min_loss : 1.0f;
    vec->avg_loss = (legit_count > 0) ? (float)(sum_loss / (double)legit_count) : 1.0f;
}

int noyer_vec_step(NoyerVec* vec) {
    if (!vec) return 0;

    int any_win = 0;
    double sum_loss = 0.0;
    float min_loss = 1e9f;
    int legit_count = 0;

    // Reset step-specific win flags
    memset(vec->win_buf, 0, vec->num_envs * sizeof(uint8_t));

    #pragma omp parallel for schedule(static) reduction(+:sum_loss) reduction(min:min_loss) reduction(|:any_win) reduction(+:legit_count)
    for (int i = 0; i < vec->num_envs; i++) {
        Noyer* env = &vec->envs[i];

        // Ensure action opcode is in valid range
        int act = (int)vec->act_buf[i];
        if (act < 0 || act >= NUM_OPCODES) act = OP_NOOP;
        env->actions[0] = (float)act;

        c_step(env);

        if (!env->is_scaffolding) {
            float cur_loss = env->prev_loss;
            sum_loss += (double)cur_loss;
            if (cur_loss < min_loss) min_loss = cur_loss;
            legit_count++;
        }

        // Trap 1: Safely capture winning tape preserved inside env before c_reset (The g2048.h Guard)
        if (env->was_solved && !env->is_scaffolding) {
            vec->win_buf[i] = 1;
            vec->win_tape_lens[i] = env->last_winning_tape_len;
            if (env->last_winning_tape_len > 0) {
                memcpy(&vec->win_tapes[(size_t)i * MAX_TAPE_LEN], env->last_winning_tape,
                       env->last_winning_tape_len * sizeof(uint8_t));
            }
            any_win = 1;
        }
    }

    vec->min_loss = (legit_count > 0) ? min_loss : 1.0f;
    vec->avg_loss = (legit_count > 0) ? (float)(sum_loss / (double)legit_count) : 1.0f;

    return any_win;
}

void noyer_vec_destroy(NoyerVec* vec) {
    if (!vec) return;

    if (vec->envs) {
        for (int i = 0; i < vec->num_envs; i++) {
            c_close(&vec->envs[i]);
        }
        free(vec->envs);
    }
    go_explore_archive_destroy(&vec->archive);
    if (vec->obs_buf) free(vec->obs_buf);
    if (vec->act_buf) free(vec->act_buf);
    if (vec->rew_buf) free(vec->rew_buf);
    if (vec->term_buf) free(vec->term_buf);
    if (vec->win_buf) free(vec->win_buf);
    if (vec->win_tapes) free(vec->win_tapes);
    if (vec->win_tape_lens) free(vec->win_tape_lens);
    free(vec);
}

float* noyer_vec_get_obs(NoyerVec* vec) { return vec ? vec->obs_buf : NULL; }
float* noyer_vec_get_actions(NoyerVec* vec) { return vec ? vec->act_buf : NULL; }
float* noyer_vec_get_rewards(NoyerVec* vec) { return vec ? vec->rew_buf : NULL; }
float* noyer_vec_get_terminals(NoyerVec* vec) { return vec ? vec->term_buf : NULL; }
uint8_t* noyer_vec_get_wins(NoyerVec* vec) { return vec ? vec->win_buf : NULL; }
uint8_t* noyer_vec_get_win_tapes(NoyerVec* vec) { return vec ? vec->win_tapes : NULL; }
int* noyer_vec_get_win_tape_lens(NoyerVec* vec) { return vec ? vec->win_tape_lens : NULL; }
int noyer_vec_get_obs_size(NoyerVec* vec) { return vec ? vec->obs_size : 0; }
int noyer_vec_get_dim(NoyerVec* vec) { return vec ? vec->dim : 0; }
int noyer_vec_get_num_envs(NoyerVec* vec) { return vec ? vec->num_envs : 0; }
float noyer_vec_get_min_loss(NoyerVec* vec) { return vec ? vec->min_loss : 1.0f; }
float noyer_vec_get_avg_loss(NoyerVec* vec) { return vec ? vec->avg_loss : 1.0f; }

int noyer_vec_get_archive_cells(NoyerVec* vec) {
    return vec ? vec->archive.num_occupied : 0;
}

float noyer_vec_get_archive_min_loss(NoyerVec* vec) {
    return vec ? vec->archive.min_loss_discovered : 1.0f;
}

int noyer_vec_get_max_tape_len(NoyerVec* vec) {
    (void)vec;
    return MAX_TAPE_LEN;
}

int noyer_vec_check_local_attractor(
    NoyerVec* vec,
    float* out_mat_a,
    float* out_mat_b,
    float* out_loss,
    float* out_min_neighbor_loss,
    uint8_t* out_tape,
    int* out_tape_len,
    int* out_bin_idx
) {
    if (!vec || !GLOBAL_PROBLEM_LOADED) return 0;

    LocalAttractorReport report;
    memset(&report, 0, sizeof(report));

    bool is_attractor = go_explore_check_local_attractor(&vec->archive, &GLOBAL_PROBLEM, &report);
    if (!is_attractor) return 0;

    int dim = GLOBAL_PROBLEM.active_dim;
    int coeffs = dim * dim;

    if (out_mat_a) memcpy(out_mat_a, report.mat_a, coeffs * sizeof(float));
    if (out_mat_b) memcpy(out_mat_b, report.mat_b, coeffs * sizeof(float));
    if (out_loss) *out_loss = report.attractor_loss;
    if (out_min_neighbor_loss) *out_min_neighbor_loss = report.min_neighbor_loss;
    if (out_tape && report.tape_len > 0) {
        memcpy(out_tape, report.tape, report.tape_len * sizeof(uint8_t));
    }
    if (out_tape_len) *out_tape_len = (int)report.tape_len;
    if (out_bin_idx) *out_bin_idx = report.bin_idx;

    return 1;
}

void noyer_vec_penalize_attractor(NoyerVec* vec, int bin_idx, int penalty) {
    if (!vec || penalty <= 0) return;
    go_explore_penalize_cell(&vec->archive, bin_idx, (uint32_t)penalty);
}

void noyer_vec_set_scaffolding_ratio(NoyerVec* vec, float ratio) {
    if (!vec || !vec->envs) return;
    for (int i = 0; i < vec->num_envs; i++) {
        vec->envs[i].scaffolding_ratio = ratio;
    }
}

void noyer_vec_set_geo_weight(NoyerVec* vec, float weight) {
    if (!vec || !vec->envs) return;
    for (int i = 0; i < vec->num_envs; i++) {
        vec->envs[i].geo_weight = weight;
    }
}


