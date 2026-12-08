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
    TRANSFORM_LEFT_MULT      = 1,
    TRANSFORM_DISCRETE_VECTOR = 2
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
 *   where v_r is the multiplicity vector of elements mapped to coordinate r.
 * - LOSS_IMAGE_DEFECT (7): Normalized image cardinality defect (|Im(f)| - target_rank) / (d - target_rank).
 * - LOSS_DISCRETE_HAMMING (8): Normalized Hamming distance to target endomorphism (1/d) * sum_x [f(x) != f_target(x)].
 */
typedef enum {
    LOSS_LIE_SOLVABILITY         = 0,
    LOSS_SYMPLECTIC_IDENTITY     = 1,
    LOSS_INVARIANT_SUBSPACE      = 2,
    LOSS_SPECTRAL_DIAGONAL       = 3,
    LOSS_TARGET_MATRIX           = 4,
    LOSS_SUBSPACE_CONTAINMENT    = 5,
    LOSS_PAIRWISE_SYNCHRONIZING  = 6,
    LOSS_IMAGE_DEFECT            = 7,
    LOSS_DISCRETE_HAMMING        = 8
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

// ---------------------------------------------------------------------------
// CUDA Swarm Problem Configuration
// Contiguous host pointers and metadata passed to the GPU initialization engine.
// ---------------------------------------------------------------------------
typedef struct {
    int dim;                        // Algebraic matrix dimension d (e.g. 8, 16, 48, 256)
    int num_generators;             // Total active generator count K (including identity)
    int transform_type;             // 0 = TRANSFORM_CONJUGACY_PAIR, 1 = TRANSFORM_LEFT_MULT, 2 = TRANSFORM_DISCRETE_VECTOR
    int loss_mode;                  // 0..8 (e.g. 6 = LOSS_PAIRWISE_SYNCHRONIZING, 7 = LOSS_IMAGE_DEFECT, 8 = LOSS_DISCRETE_HAMMING)
    int algebra_type;               // 0 = ALGEBRA_GROUP, 1 = ALGEBRA_MONOID
    int target_rank;                // Target rank bound for monoid problems
    float base_norm;                // Base matrix Frobenius norm squared ||A_0||_F^2
    const float* init_a;            // (dim, dim) initial ground state matrix
    const float* init_b;            // (dim, dim) initial auxiliary matrix (if conjugacy pair)
    const float* target_mask;       // (dim, dim) target matrix or subspace projector
    const float* generators;        // (num_generators * dim * dim) stacked generator matrices
    const float* gen_invs;          // (num_generators * dim * dim) optional explicit inverse matrices (used in conjugacy mode if provided)
    const int* inverse_table;       // (num_generators) inverse mapping table: G_inv[k] (255 if none)
    const uint8_t* idempotent_mask; // (num_generators) boolean mask: 1 if G_k^2 = G_k
    const uint8_t* init_vec_u8;     // (dim) initial transition vector (if d <= 256)
    const uint8_t* gen_vecs_u8;     // (num_generators * dim) stacked generator transition vectors (d <= 256)
    const uint16_t* init_vec_u16;   // (dim) reserved for d > 256 transition vectors (not yet supported on GPU)
    const uint16_t* gen_vecs_u16;   // (num_generators * dim) reserved for d > 256 transition vectors (not yet supported on GPU)
    const uint8_t* target_vec_u8;   // (dim) target transition vector (if d <= 256)
    const uint16_t* target_vec_u16; // (dim) reserved for d > 256 target vectors (not yet supported on GPU)
    int num_envs;                   // Number of parallel search environments E (default 1)
    float archive_ratio;            // Reseed fraction on plateau (<= 0 uses default 0.20f)
    int stagnation_limit;           // Consecutive stagnant depths before reseed (<= 0 uses default 3)
} CudaProblemConfig;

// ---------------------------------------------------------------------------
// Search Performance & Telemetry Statistics
// High-resolution hardware counters and telemetry populated during search.
// ---------------------------------------------------------------------------
typedef struct {
    int depth_reached;              // Maximum frontier depth traversed or winning depth + 1
    long long total_nodes_expanded; // Total candidate matrices generated across all depths
    double duration_sec;            // Total wall-clock search duration in seconds
    double throughput_m_sps;        // Effective expansions throughput in Millions of States/sec (SPS)
    float min_defect;               // Lowest defect metric achieved by the swarm
    int solved;                     // 1 if target threshold reached, 0 otherwise
    int winning_word_len;           // Length of the certified winning or attractor word
    int plateau_detected_steps;     // Depths where variance controller triggered plateau mode (var < 0.02)
    float plateau_min_variance;     // Minimum beam variance observed on neutral manifolds
    int adaptive_reseed_count;      // Total states reseeded from the Go-Explore milestone archive
    int horizon_extended;           // 1 if search horizon was automatically extended 1.5x on plateaus
    int stratum_flushes;            // Number of Stratified Generational Memory transposition table flushes
    int num_envs;                   // Number of parallel environments active
    int winning_env_id;             // Index of the environment that found the solution
} CudaSwarmStats;

// Opaque swarm handle encapsulating preallocated double-buffered GPU VRAM
typedef struct CudaSwarmContext CudaSwarmContext;

// ---------------------------------------------------------------------------
// Lifecycle & Execution API
// ---------------------------------------------------------------------------

/**
 * Creates and initializes the native GPU search engine.
 */
CudaSwarmContext* serrex_cuda_swarm_create(
    const CudaProblemConfig* config,
    int beam_width,
    int max_depth,
    float hash_delta,
    float solve_threshold
);

/**
 * Executes multi-depth search 100% on GPU with zero Python in the loop.
 */
int serrex_cuda_swarm_search(
    CudaSwarmContext* ctx,
    int max_steps,
    float timeout_sec,
    int* out_word,
    int out_word_capacity,
    CudaSwarmStats* out_stats
);

/**
 * Automatically calculates optimal environment count E and beam width B based on available GPU VRAM.
 */
int serrex_cuda_swarm_auto_scale(
    const CudaProblemConfig* config,
    int max_depth,
    int* out_num_envs,
    int* out_beam_width
);

/**
 * Destroys context and frees all device VRAM buffers, cuBLAS handles, CUDA streams,
 * and pinned host memory mappings.
 */
void serrex_cuda_swarm_destroy(CudaSwarmContext* ctx);

#ifdef __cplusplus
}
#endif

#endif // SERREX_H
