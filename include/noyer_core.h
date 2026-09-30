#ifndef NOYER_CORE_H
#define NOYER_CORE_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#ifndef NOYER_DIM
#define NOYER_DIM 8
#endif

// Ensure even dimension for signed permutations and symplectic block structures
#if defined(__cplusplus)
static_assert(NOYER_DIM % 2 == 0, "NOYER_DIM must be an even integer");
#else
_Static_assert(NOYER_DIM % 2 == 0, "NOYER_DIM must be an even integer");
#endif

#define MAX_DIM 16
#define NUM_OPCODES 15  // OP_0 is NOOP + 14 active generators
#define MAX_COEFFS (MAX_DIM * MAX_DIM)
#define NUM_TELEMETRY 10

// Default reward and terminal penalty hyperparameters
#define DEFAULT_SHAPING_WEIGHT         0.05f
#define DEFAULT_TRUNC_DISTANCE_PENALTY 2.0f
#define DEFAULT_TRUNC_FAILURE_COST     5.0f
#define DEFAULT_TRUNC_LOSS_CAP         5.0f

// Algebraic boundary & scale-invariant reward constants
#define MAX_DILATION_RATIO             10.0f
#define BOARD_JAM_PENALTY              (-1.0f)
#define LOG_REWARD_EPS                 1e-12f
#define DEFAULT_STEP_PENALTY           0.01f
#define NUM_LOOKAHEAD                  15
#define DEFAULT_GEO_WEIGHT             0.05f

// 32-byte AVX alignment macro
#define RAW_OBS_SIZE (3 * NOYER_DIM * NOYER_DIM + NUM_TELEMETRY + NUM_LOOKAHEAD)
#define OBS_PADDING ((8 - (RAW_OBS_SIZE % 8)) % 8)
#define OBS_SIZE (RAW_OBS_SIZE + OBS_PADDING)

#if defined(__cplusplus)
static_assert(OBS_SIZE % 8 == 0, "OBS_SIZE must be a multiple of 8 floats (32-byte AVX aligned)");
#else
_Static_assert(OBS_SIZE % 8 == 0, "OBS_SIZE must be a multiple of 8 floats (32-byte AVX aligned)");
#endif

// Canonical PufferLib 5.0 Agent struct definition
#ifndef PUF_AGENT_DEFINED
#define PUF_AGENT_DEFINED
typedef struct Agent {
    float* observations;
    float* actions;
    float* rewards;
    float* terminals;
    unsigned char* action_mask;
    int policy;
} Agent;
#endif

// Transformation dispatch modes
typedef enum {
    TRANSFORM_CONJUGACY_PAIR = 0, // (A, B) -> (g * A * g^{-1}, g * B * g^{-1})
    TRANSFORM_LEFT_MULT      = 1  // S -> g * S
} TransformType;

// Loss evaluation modes
typedef enum {
    LOSS_LIE_SOLVABILITY     = 0, // ||lower_tri(A)||^2 + ||lower_tri(B)||^2
    LOSS_SYMPLECTIC_IDENTITY = 1, // ||S - I||^2 / d
    LOSS_INVARIANT_SUBSPACE  = 2, // ||(I - Pi) * S * Pi||^2
    LOSS_SPECTRAL_DIAGONAL   = 3  // (||off_diag(A)||^2 + ||off_diag(B)||^2) / base_norm
} LossMode;

// Telemetry offsets in observation vector (10 float features matching Log capacity)
#define TELEM_LAMBDA          0
#define TELEM_DIM_RATIO       1
#define TELEM_STEP_RATIO      2
#define TELEM_REMAINING_RATIO 3 // (T - t) / T horizon awareness (POMDP fix)
#define TELEM_TAPE_RATIO      4
#define TELEM_CURRENT_LOSS    5
#define TELEM_LOSS_DELTA      6
#define TELEM_SUCCESS_RATE    7
#define TELEM_LAST_ACTION     8
#define TELEM_CRITICAL_PHASE  9

// 64-byte aligned ABI struct for zero-copy problem definition (18,496 bytes total)
typedef struct __attribute__((aligned(64))) {
    // Header (16 bytes)
    uint32_t problem_id;
    uint8_t active_dim;        // Active dimension d <= NOYER_DIM
    uint8_t transform_type;    // TransformType enum
    uint8_t loss_mode;         // LossMode enum
    uint8_t max_steps;         // Horizon limit (default 64)
    uint8_t num_opcodes;       // NUM_OPCODES (15)
    uint8_t benchmark_id;      // 0: Lie Solvability, 1: Symplectic Recovery
    uint8_t is_instance;       // 0: ADR curriculum benchmark, 1: exact instance solving mode
    uint8_t reserved[5];

    // O(1) Peephole cancellation table (15 bytes + 1 pad = 16 bytes)
    uint8_t inverse_table[NUM_OPCODES];
    uint8_t pad0;

    // Initial canonical state matrices (2 * MAX_COEFFS * 4 bytes = 2048 bytes)
    float state_a[MAX_COEFFS];
    float state_b[MAX_COEFFS];

    // Projection mask / invariant target (1024 bytes)
    float target_mask[MAX_COEFFS];

    // Discrete action generator matrices: 15 * MAX_COEFFS * 4 bytes = 15,360 bytes
    float generators[NUM_OPCODES][MAX_COEFFS];

    // Normalization & cacheline pad (32 bytes)
    float base_norm;
    uint8_t pad1[28];
} ProblemDescriptor;

#if defined(__cplusplus)
static_assert(sizeof(ProblemDescriptor) == 18496, "ProblemDescriptor size must be 18496 bytes");
#else
_Static_assert(sizeof(ProblemDescriptor) == 18496, "ProblemDescriptor size must be 18496 bytes");
#endif

#endif // NOYER_CORE_H
