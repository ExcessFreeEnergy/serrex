#ifndef SERREX_CUDA_SWARM_H
#define SERREX_CUDA_SWARM_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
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
    const float* gen_invs;          // (num_generators * dim * dim) stacked inverse generators (optional)
    const int* inverse_table;       // (num_generators) inverse mapping table: G_inv[k] (255 if none)
    const uint8_t* idempotent_mask; // (num_generators) boolean mask: 1 if G_k^2 = G_k
    const uint8_t* init_vec_u8;     // (dim) initial transition vector (if d <= 256)
    const uint8_t* gen_vecs_u8;     // (num_generators * dim) stacked generator transition vectors (d <= 256)
    const uint16_t* init_vec_u16;   // (dim) initial transition vector (if d > 256)
    const uint16_t* gen_vecs_u16;   // (num_generators * dim) stacked generator transition vectors (d > 256)
    const uint8_t* target_vec_u8;   // (dim) target transition vector (if d <= 256)
    const uint16_t* target_vec_u16; // (dim) target transition vector (if d > 256)
    int num_envs;                   // Number of parallel search environments E (default 1)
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
 * - Allocates double-buffered ping-pong frontier matrices in device memory.
 * - Allocates contiguous cuBLAS GEMM output buffers for Tensor Core batch expansions.
 * - Initializes the 67,108,864-slot (536 MB) GPU transposition table with atomicCAS insertion.
 * - Allocates host-mapped zero-copy pinned flags for non-blocking asynchronous polling:
 *   * h_pinned_solve_flag: Device signals goal discovery directly to host.
 *   * h_pinned_stratum_flag: Device signals rank stratum transition to trigger table flushes.
 * - Initializes the on-chip Go-Explore milestone archive (8,192 states).
 *
 * All allocations occur once during setup. Zero memory is allocated during search iterations.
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
 *
 * Iteration Pipeline:
 * 1. cuBLAS GEMM Expansion: Generates B * K candidate matrices simultaneously on Tensor Cores.
 * 2. Fused Defect, Hash & Pruning Kernel:
 *    - Applies immediate inverse/idempotent action pruning.
 *    - Evaluates objective loss mode (including Gauge-Invariant Quotient Loss).
 *    - Computes 16-D random projection hash with Murmur3 open-addressing deduplication.
 *    - Assigns 64-bit RadixSort keys (high 32 bits = defect, low 32 bits = hash tie-breaker).
 * 3. CUB RadixSort: Sorts B * K candidates strictly by defect and uniform hash tie-breaker.
 * 4. Fused Dynamic Variance Controller:
 *    - Evaluates beam mean and variance in < 1.5 microseconds.
 *    - Detects flat neutral plateaus (var < 0.02) and activates Go-Explore reseeding.
 *    - Detects discrete rank stratum transitions (delta_best > 1e-4) and flags memory flushes.
 * 5. Fused Frontier Gather & Milestone Archive Kernel:
 *    - Gathers top B candidates into the next frontier.
 *    - Injects diverse stepping stones from the Go-Explore archive upon stagnation.
 *    - Records diverse milestones across beam blocks into the archive.
 * 6. Non-blocking tape copy and host-mapped poll:
 *    - Asynchronously flushes d_hash_table via cudaMemsetAsync if stratum transition occurred.
 *    - Non-blocking volatile read of h_pinned_solve_flag terminates loop instantly on discovery.
 *
 * Returns 1 if solved within threshold, 0 otherwise.
 * out_word: Preallocated array of at least max_depth integers to receive the winning word.
 */
int serrex_cuda_swarm_search(
    CudaSwarmContext* ctx,
    int max_steps,
    float timeout_sec,
    int* out_word,
    CudaSwarmStats* out_stats
);

/**
 * Automatically calculates optimal environment count E and beam width B based on available GPU VRAM.
 * Returns 0 on success, negative error code on failure.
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

#endif // SERREX_CUDA_SWARM_H
