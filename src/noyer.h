#ifndef NOYER_H
#define NOYER_H

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <omp.h>

#ifdef __cplusplus
extern "C" {
#ifndef restrict
#define restrict __restrict__
#endif
#endif

// ---------------------------------------------------------------------------
// Core Constants & Macros
// ---------------------------------------------------------------------------
#ifndef NOYER_DIM
#define NOYER_DIM 16
#endif

#define MAX_DIM 16
#define NUM_OPCODES 15
#define MAX_COEFFS (MAX_DIM * MAX_DIM)
#define NUM_TELEMETRY 10
#define NUM_LOOKAHEAD 15
#define MAX_TAPE_LEN 256
#define NUM_ARCHIVE_BINS 64
#define MAX_SCRAMBLE_STEPS 16
#define TORUS_ALPHA 0.05f

#define DEFAULT_SHAPING_WEIGHT         0.05f
#define DEFAULT_TRUNC_DISTANCE_PENALTY 2.0f
#define DEFAULT_TRUNC_FAILURE_COST     5.0f
#define DEFAULT_TRUNC_LOSS_CAP         5.0f
#define DEFAULT_STEP_PENALTY           0.01f
#define DEFAULT_GEO_WEIGHT             0.05f
#define DEFAULT_SOLVE_THRESHOLD        1e-3f
#define MAX_DILATION_RATIO             10.0f
#define BOARD_JAM_PENALTY              (-1.0f)
#define LOG_REWARD_EPS                 1e-12f

// 32-byte AVX-aligned observation vector size
#define RAW_OBS_SIZE (3 * NOYER_DIM * NOYER_DIM + NUM_TELEMETRY + NUM_LOOKAHEAD)
#define OBS_PADDING ((8 - (RAW_OBS_SIZE % 8)) % 8)
#define OBS_SIZE (RAW_OBS_SIZE + OBS_PADDING)
#define NUM_ATNS 1
#define ACT_SIZES {NUM_OPCODES}

#if defined(from_float) && !defined(PRECISION_FLOAT)
typedef precision_t obs_t;
#else
typedef float obs_t;
#endif

#if defined(PUFFERLIB_BUILD_MAIN)
#include "ini.h"
#include "pufferenv.h"
#endif

#if defined(__cplusplus)
static_assert(NOYER_DIM % 2 == 0, "NOYER_DIM must be an even integer");
static_assert(OBS_SIZE % 8 == 0, "OBS_SIZE must be a multiple of 8 floats");
#else
_Static_assert(NOYER_DIM % 2 == 0, "NOYER_DIM must be an even integer");
_Static_assert(OBS_SIZE % 8 == 0, "OBS_SIZE must be a multiple of 8 floats");
#endif

enum {
    OP_NOOP = 0, OP_GEN_1 = 1, OP_GEN_2 = 2, OP_GEN_3 = 3, OP_GEN_4 = 4,
    OP_GEN_5 = 5, OP_GEN_6 = 6, OP_GEN_7 = 7, OP_GEN_8 = 8, OP_GEN_9 = 9,
    OP_GEN_10 = 10, OP_GEN_11 = 11, OP_GEN_12 = 12, OP_GEN_13 = 13, OP_GEN_14 = 14,
    OP_1 = 1, OP_2 = 2, OP_3 = 3, OP_4 = 4, OP_5 = 5, OP_6 = 6, OP_7 = 7,
    OP_8 = 8, OP_9 = 9, OP_10 = 10, OP_11 = 11, OP_12 = 12, OP_13 = 13, OP_14 = 14
};

#define NO_INVERSE 255

typedef enum {
    ALGEBRA_GROUP  = 0,
    ALGEBRA_MONOID = 1
} AlgebraType;

extern const uint8_t INVERSE_TABLE_SOLVABLE[NUM_OPCODES];
extern const uint8_t INVERSE_TABLE_SYMPLECTIC[NUM_OPCODES];

typedef enum {
    TRANSFORM_CONJUGACY_PAIR = 0,
    TRANSFORM_LEFT_MULT      = 1
} TransformType;

typedef enum {
    LOSS_LIE_SOLVABILITY      = 0,
    LOSS_SYMPLECTIC_IDENTITY  = 1,
    LOSS_INVARIANT_SUBSPACE   = 2,
    LOSS_SPECTRAL_DIAGONAL    = 3,
    LOSS_TARGET_MATRIX        = 4,
    LOSS_SUBSPACE_CONTAINMENT = 5
} LossMode;

#define TELEM_LAMBDA          0
#define TELEM_DIM_RATIO       1
#define TELEM_STEP_RATIO      2
#define TELEM_REMAINING_RATIO 3
#define TELEM_TAPE_RATIO      4
#define TELEM_CURRENT_LOSS    5
#define TELEM_LOSS_DELTA      6
#define TELEM_SUCCESS_RATE    7
#define TELEM_LAST_ACTION     8
#define TELEM_CRITICAL_PHASE  9

// ---------------------------------------------------------------------------
// Struct Definitions (PufferLib Ocean ABI)
// ---------------------------------------------------------------------------
#if !defined(PUFFERENV_H) && !defined(PUFFERLIB_BUILD_MAIN)
#ifndef PUF_AGENT_DEFINED
#define PUF_AGENT_DEFINED
typedef struct Agent {
    obs_t* observations;
    float* actions;
    float* rewards;
    float* terminals;
    unsigned char* action_mask;
    int policy;
} Agent;
#endif
#endif

// 40-byte float-packed Log struct adhering strictly to PufferLib ABI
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
typedef struct Log Log;

#if defined(__cplusplus)
static_assert(sizeof(Log) % sizeof(float) == 0, "Log must be float-packed");
#else
_Static_assert(sizeof(Log) % sizeof(float) == 0, "Log must be float-packed");
#endif

// 64-byte aligned ABI struct for zero-copy problem definition (18,496 bytes)
typedef struct __attribute__((aligned(64))) {
    uint32_t problem_id;
    uint8_t active_dim;
    uint8_t transform_type;
    uint8_t loss_mode;
    uint8_t max_steps;
    uint8_t num_opcodes;
    uint8_t benchmark_id;
    uint8_t is_instance;
    uint8_t algebra_type;
    uint8_t target_rank;
    uint8_t reserved0;
    uint16_t idempotent_mask;

    uint8_t inverse_table[NUM_OPCODES];
    uint8_t pad0;

    float state_a[MAX_COEFFS];
    float state_b[MAX_COEFFS];
    float target_mask[MAX_COEFFS];
    float generators[NUM_OPCODES][MAX_COEFFS];

    float base_norm;
    uint8_t pad1[28];
} ProblemDescriptor;

#if defined(__cplusplus)
static_assert(sizeof(ProblemDescriptor) == 18496, "ProblemDescriptor size must be 18496 bytes");
#else
_Static_assert(sizeof(ProblemDescriptor) == 18496, "ProblemDescriptor size must be 18496 bytes");
#endif

// Go-Explore Stepping-Stone Archive
typedef struct __attribute__((aligned(64))) {
    float mat_a[MAX_COEFFS];
    float mat_b[MAX_COEFFS];
    float loss;
    uint16_t tape_len;
    uint8_t tape[MAX_TAPE_LEN];
    uint32_t visit_count;
    uint32_t step_discovered;
    bool occupied;
} ArchiveCell;

typedef struct __attribute__((aligned(64))) {
    ArchiveCell cells[NUM_ARCHIVE_BINS];
    omp_lock_t bin_locks[NUM_ARCHIVE_BINS];
    omp_lock_t global_lock;
    int occupied_indices[NUM_ARCHIVE_BINS];
    int num_occupied;
    float initial_loss;
    float min_loss_discovered;
    float archive_reset_prob;
    bool enabled;
} GoExploreArchive;

typedef struct {
    bool is_attractor;
    float attractor_loss;
    float min_neighbor_loss;
    int num_1hop_checked;
    int num_2hop_checked;
    float mat_a[MAX_COEFFS];
    float mat_b[MAX_COEFFS];
    uint8_t tape[MAX_TAPE_LEN];
    uint16_t tape_len;
    int bin_idx;
} LocalAttractorReport;

typedef struct Client Client;

// PufferLib Environment Struct for Noyer
typedef struct Env {
    Log log;
    Agent agents[1];
    int tag;
    int boundary_reached;
    float* observations;
    float* actions;
    float* rewards;
    float* terminals;

    int num_agents;
    unsigned int rng;
    int tick;
    int max_steps;
    float episode_return;

    int benchmark_id;
    int dim;
    TransformType transform_type;
    LossMode loss_mode;

    const ProblemDescriptor* problem;
    float base_norm;

    float mat_a[MAX_COEFFS];
    float mat_b[MAX_COEFFS];

    float lambda;
    float homotopy_step;
    float curriculum_thresh;
    float curriculum_fail;
    int curriculum_window;
    int curriculum_count;
    int curriculum_successes;

    float replay_prob;
    float replay_min_lambda;
    float replay_max_lambda;
    float episode_lambda;
    bool is_replay;

    uint8_t scramble_tape[MAX_TAPE_LEN];
    int scramble_len;
    uint8_t agent_tape[MAX_TAPE_LEN];
    int agent_tape_len;
    uint8_t last_winning_tape[MAX_TAPE_LEN];
    int last_winning_tape_len;
    bool was_solved;
    int last_action;

    float scaffolding_ratio;
    bool is_scaffolding;

    GoExploreArchive* archive;

    float prev_loss;
    float shaping_weight;
    float step_penalty;
    float solve_threshold;
    float trunc_distance_penalty;
    float trunc_failure_cost;
    float trunc_loss_cap;
    float geo_weight;

    uint8_t current_rank;
    uint16_t singular_mask;

    Client* client;
} Env;
typedef struct Env Noyer;

typedef struct NoyerVec NoyerVec;

// Shared global problem descriptor
extern ProblemDescriptor GLOBAL_PROBLEM;
extern volatile bool GLOBAL_PROBLEM_LOADED;

// ---------------------------------------------------------------------------
// Public API Function Prototypes
// ---------------------------------------------------------------------------

// Matrix operations
void matmul8x8_avx2(float* restrict out, const float* restrict a, const float* restrict b);
void matmul16x16_avx2(float* restrict out, const float* restrict a, const float* restrict b);
void matmul_generic(float* restrict out, const float* restrict a, const float* restrict b, int dim);
void matmul_d(double* out, const double* a, const double* b, int dim);
void mat_identity_f(float* m, int dim);
void mat_identity_d(double* m, int dim);
void apply_group_action(float* mat_a, float* mat_b, const float* gen, const float* gen_inv, int dim, TransformType transform_type);
int matrix_rank_approx(const float* mat, int dim, float tol);

static inline void matmul_fast(float* restrict out, const float* restrict a, const float* restrict b, int dim) {
#if defined(__AVX2__) && defined(__FMA__)
    if (dim == 8) { matmul8x8_avx2(out, a, b); return; }
    if (dim == 16) { matmul16x16_avx2(out, a, b); return; }
#endif
    matmul_generic(out, a, b, dim);
}

// Invariants & Loss functions
float frobenius_norm_sq(const float* m, int dim);
float lower_triangular_norm_sq(const float* m, int dim);
float loss_lie_solvability(const float* a, const float* b, int dim, float base_norm);
float symplectic_defect_sq(const float* s, int dim);
float loss_symplectic_identity(const float* s, int dim);
float loss_invariant_subspace(const float* s, const float* pi, int dim);
float loss_spectral_diagonal(const float* a, const float* b, int dim, float base_norm);
float loss_target_matrix(const float* s, const float* target, int dim, float base_norm);
float loss_subspace_containment(const float* s, const float* pi, int dim, float base_norm);
float compute_loss(LossMode mode, const float* a, const float* b, const float* target_mask, int dim, float base_norm);
float compute_total_loss(LossMode mode, const float* a, const float* b, const float* target_mask, int dim, float base_norm, float geo_weight, TransformType transform_type);
bool is_manifold_dilated(const float* s, int dim, float base_norm);
float compute_log_ratio_reward(float prev_loss, float current_loss, float step_penalty);
float compute_log_candidate_delta(float current_loss, float cand_loss);

// Peephole Rewriter
int peephole_push(uint8_t* tape, int* tape_len, int max_len, uint8_t op, const uint8_t* inv_table);
int peephole_push_ex(uint8_t* tape, int* tape_len, int max_len, uint8_t op, const uint8_t* inv_table, uint16_t idempotent_mask);

// Problem Loading & Synthetic Generators
bool load_problem_descriptor(const char* filename);
void init_global_problem_default(int benchmark_id, int dim, int max_steps);
void generate_solvable_isa(float generators[NUM_OPCODES][MAX_COEFFS], uint8_t inverse_table[NUM_OPCODES], int dim, float alpha);
void generate_symplectic_isa(float generators[NUM_OPCODES][MAX_COEFFS], uint8_t inverse_table[NUM_OPCODES], int dim, float alpha);

// Homotopy & ADR curriculum
int generate_scramble_tape(uint8_t* tape, float lambda, int max_k, const uint8_t* inv_table, int num_opcodes, unsigned int* rng);
int generate_optimal_solution(const uint8_t* scramble_tape, int k, const uint8_t* inv_table, uint8_t* solution_tape);
void apply_homotopy_scramble(float* mat_a_out, float* mat_b_out, const float* canonical_a, const float* canonical_b, const uint8_t* tape, int k, int benchmark_id, int dim, float alpha, int transform_type);
void update_adr_curriculum(float* lambda, int* count, int* successes, bool solved, int window, float thresh, float fail_thresh, float step);

// Go-Explore Archive
int go_explore_loss_to_bin(float loss, float initial_loss);
void go_explore_archive_init(GoExploreArchive* archive, float initial_loss, float reset_prob, bool enabled);
void go_explore_archive_destroy(GoExploreArchive* archive);
bool go_explore_try_insert(GoExploreArchive* archive, const float* mat_a, const float* mat_b, float loss, const uint8_t* tape, uint16_t tape_len, int dim, uint32_t step);
const ArchiveCell* go_explore_sample_stepping_stone(GoExploreArchive* archive, unsigned int* rng);
bool go_explore_check_local_attractor(GoExploreArchive* archive, const ProblemDescriptor* prob, LocalAttractorReport* report);
void go_explore_penalize_cell(GoExploreArchive* archive, int bin_idx, int penalty);

// Environment Lifecycle
void init_noyer_env(Noyer* env, int benchmark, int dim, int max_steps, float lambda_init, float step_penalty, float shaping_weight);
void sync_agent_buffers(Noyer* env);
void write_observation(Noyer* env, float current_loss, float loss_delta);
void write_observation_full(Noyer* env, float current_loss, float loss_delta);
void reset_instance_env(Noyer* env);
void c_reset(Noyer* env);
void c_step(Noyer* env);
void c_render(Noyer* env);
void c_close(Noyer* env);

// Vectorized Multi-Environment API
NoyerVec* noyer_vec_create(int num_envs, const char* bin_path, int num_threads);
NoyerVec* noyer_vec_create_ex(int num_envs, const char* bin_path, int num_threads, bool enable_archive, float archive_reset_prob);
void noyer_vec_reset(NoyerVec* vec);
int noyer_vec_step(NoyerVec* vec);
void noyer_vec_destroy(NoyerVec* vec);

float* noyer_vec_get_obs(NoyerVec* vec);
float* noyer_vec_get_actions(NoyerVec* vec);
float* noyer_vec_get_rewards(NoyerVec* vec);
float* noyer_vec_get_terminals(NoyerVec* vec);
uint8_t* noyer_vec_get_wins(NoyerVec* vec);
uint8_t* noyer_vec_get_win_tapes(NoyerVec* vec);
int* noyer_vec_get_win_tape_lens(NoyerVec* vec);
int noyer_vec_get_obs_size(NoyerVec* vec);
int noyer_vec_get_dim(NoyerVec* vec);
int noyer_vec_get_num_envs(NoyerVec* vec);
float noyer_vec_get_min_loss(NoyerVec* vec);
float noyer_vec_get_avg_loss(NoyerVec* vec);
int noyer_vec_get_archive_cells(NoyerVec* vec);
float noyer_vec_get_archive_min_loss(NoyerVec* vec);
int noyer_vec_get_max_tape_len(NoyerVec* vec);
int noyer_vec_check_local_attractor(NoyerVec* vec, float* out_mat_a, float* out_mat_b, float* out_loss, float* out_min_neighbor_loss, uint8_t* out_tape, int* out_tape_len, int* out_bin_idx);
void noyer_vec_penalize_attractor(NoyerVec* vec, int bin_idx, int penalty);
void noyer_vec_set_scaffolding_ratio(NoyerVec* vec, float ratio);
void noyer_vec_set_geo_weight(NoyerVec* vec, float weight);

#ifdef __cplusplus
}
#endif

#endif // NOYER_H
