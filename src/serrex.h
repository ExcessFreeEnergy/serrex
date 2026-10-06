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

/**
 * AlgebraType: Declares algebraic structure and invertibility properties.
 * - ALGEBRA_GROUP (0): Group structure; operations are invertible, and word
 *   rewriting can utilize group relators and inverses.
 * - ALGEBRA_MONOID (1): Semigroup/Monoid structure; operations may be irreversible
 *   (e.g., projection, rank-reducing transformations, non-invertible pinches).
 *   Cayley graph navigation respects rank stratification: rk(AB) <= min(rk A, rk B).
 */
typedef enum {
    ALGEBRA_GROUP  = 0,
    ALGEBRA_MONOID = 1
} AlgebraType;

/**
 * TransformType: State transition law on the frontier representation.
 * - TRANSFORM_CONJUGACY_PAIR (0): Evaluates similarity orbit pairs
 *   (A' = G * A * G^-1, B' = G * B * G^-1) for simultaneous diagonalization,
 *   spectral decoupling, and Lie algebra representations.
 * - TRANSFORM_LEFT_MULT (1): Evaluates direct left semigroup multiplication
 *   (S' = G * S) for transformation monoids, automata reset words, and linear circuits.
 */
typedef enum {
    TRANSFORM_CONJUGACY_PAIR = 0,
    TRANSFORM_LEFT_MULT      = 1
} TransformType;

/**
 * LossMode: Objective defect metric evaluated by the GPU swarm.
 * - LOSS_LIE_SOLVABILITY (0): Lower triangular Frobenius norm; certifies solvability
 *   via simultaneous triangularization in solvable Lie varieties.
 * - LOSS_SYMPLECTIC_IDENTITY (1): Frobenius distance to identity ||A - I||_F^2 / d;
 *   certifies symplectic, unitary, or group commutators collapsing to identity.
 * - LOSS_INVARIANT_SUBSPACE (2): Invariant subspace stabilization defect.
 * - LOSS_SPECTRAL_DIAGONAL (3): Off-diagonal Frobenius norm of (A, B); certifies
 *   simultaneous diagonalizability of commuting matrices / observables.
 * - LOSS_TARGET_MATRIX (4): Direct coordinate Frobenius distance ||S - M_target||_F^2 / base_norm.
 * - LOSS_SUBSPACE_CONTAINMENT (5): Projector containment defect ||S - Pi*S||_F^2 / d.
 * - LOSS_PAIRWISE_SYNCHRONIZING (6): Gauge-Invariant Quotient Synchronizing Defect:
 *     L_sync(S) = (d^2 - sum_{r=0}^{d-1} v_r^2) / (d * (d - 1))
 *   where v_r = sum_{c=0}^{d-1} S[r, c] is the row sum (number of basis elements
 *   mapped to state r).
 *   * Gauge-Invariant: Under any cyclic rotation or permutation pi in S_d, the set
 *     of row sums {v_r} is merely permuted, guaranteeing strictly zero gradient
 *     penalty (Delta L == 0.000000) along neutral permutation orbits.
 *   * Monotonic: Every state coalescence / rank reduction strictly decreases L_sync.
 *   * Bounds: L_sync(Permutation) = 1.0, L_sync(Rank-1 Constant Map) = 0.0.
 */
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
// Exactly maps problem specification JSON into a contiguous binary descriptor
// readable by both host C/C++ runtimes and device memory.
// ---------------------------------------------------------------------------
typedef struct __attribute__((aligned(64))) {
    uint32_t problem_id;           // Unique numerical identifier
    uint8_t active_dim;            // Active algebraic dimension d (<= 16)
    uint8_t transform_type;        // TransformType: 0=CONJUGACY_PAIR, 1=LEFT_MULT
    uint8_t loss_mode;             // LossMode: 0..6
    uint8_t max_steps;             // Maximum search horizon
    uint8_t num_opcodes;           // Number of active generator matrices K
    uint8_t benchmark_id;          // Benchmark suite category
    uint8_t is_instance;           // 1 if concrete numerical instance, 0 if schema
    uint8_t algebra_type;          // AlgebraType: 0=GROUP, 1=MONOID
    uint8_t target_rank;           // Target rank bound for monoid problems
    uint8_t reserved0;             // Reserved padding
    uint16_t idempotent_mask;      // Bitmask of idempotent generators: G_k^2 = G_k

    uint8_t inverse_table[NUM_OPCODES]; // Direct inverse mapping: G_inv[k] = inv_idx (255 if none)
    uint8_t pad0;                  // 64-bit alignment padding

    float state_a[MAX_COEFFS];     // Initial ground state matrix A_0 (row-major d x d)
    float state_b[MAX_COEFFS];     // Initial auxiliary matrix B_0 (for pairs)
    float target_mask[MAX_COEFFS]; // Target mask or projection matrix Pi
    float generators[NUM_OPCODES][MAX_COEFFS]; // Up to 15 generator matrices (each d x d)

    float base_norm;               // Normalization baseline ||A_0||_F^2
    uint8_t pad1[28];              // Pad to exactly 18,496 bytes (aligned to 64 bytes)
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
