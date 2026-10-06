#ifndef SERREX_H
#define SERREX_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// Core Constants & Opcodes
// ---------------------------------------------------------------------------
#define MAX_DIM 16
#define NUM_OPCODES 15
#define MAX_COEFFS (MAX_DIM * MAX_DIM)
#define NO_INVERSE 255

enum {
    OP_NOOP = 0, OP_GEN_1 = 1, OP_GEN_2 = 2, OP_GEN_3 = 3, OP_GEN_4 = 4,
    OP_GEN_5 = 5, OP_GEN_6 = 6, OP_GEN_7 = 7, OP_GEN_8 = 8, OP_GEN_9 = 9,
    OP_GEN_10 = 10, OP_GEN_11 = 11, OP_GEN_12 = 12, OP_GEN_13 = 13, OP_GEN_14 = 14
};

typedef enum {
    ALGEBRA_GROUP  = 0,
    ALGEBRA_MONOID = 1
} AlgebraType;

typedef enum {
    TRANSFORM_CONJUGACY_PAIR = 0,
    TRANSFORM_LEFT_MULT      = 1
} TransformType;

typedef enum {
    LOSS_LIE_SOLVABILITY         = 0,
    LOSS_SYMPLECTIC_IDENTITY     = 1,
    LOSS_INVARIANT_SUBSPACE      = 2,
    LOSS_SPECTRAL_DIAGONAL       = 3,
    LOSS_TARGET_MATRIX           = 4,
    LOSS_SUBSPACE_CONTAINMENT    = 5,
    LOSS_PAIRWISE_SYNCHRONIZING  = 6
} LossMode;

// ---------------------------------------------------------------------------
// 64-byte aligned ABI struct for zero-copy problem definition (18,496 bytes)
// ---------------------------------------------------------------------------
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

#ifdef __cplusplus
}
#endif

#endif // SERREX_H
