#ifndef SERREX_CUDA_SWARM_H
#define SERREX_CUDA_SWARM_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// CUDA Swarm Problem Configuration
// ---------------------------------------------------------------------------
typedef struct {
    int dim;
    int num_generators;
    int transform_type;
    int loss_mode;
    int algebra_type;
    int target_rank;
    float base_norm;
    const float* init_a;            // (dim, dim)
    const float* init_b;            // (dim, dim)
    const float* target_mask;       // (dim, dim)
    const float* generators;        // (num_generators * dim * dim)
    const float* gen_invs;          // (num_generators * dim * dim)
    const int* inverse_table;       // (num_generators)
    const uint8_t* idempotent_mask; // (num_generators)
} CudaProblemConfig;

// ---------------------------------------------------------------------------
// Search Performance & Telemetry Statistics
// ---------------------------------------------------------------------------
typedef struct {
    int depth_reached;
    long long total_nodes_expanded;
    double duration_sec;
    double throughput_m_sps;
    float min_defect;
    int solved;
    int winning_word_len;
    int plateau_detected_steps;
    float plateau_min_variance;
    int adaptive_reseed_count;
    int horizon_extended;
    int stratum_flushes;
} CudaSwarmStats;

// Opaque swarm handle
typedef struct CudaSwarmContext CudaSwarmContext;

// ---------------------------------------------------------------------------
// Lifecycle & Execution API
// ---------------------------------------------------------------------------

/**
 * Creates and initializes the native GPU search engine.
 * Preallocates all double-buffered VRAM and on-chip data structures (< 500 MB).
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
 * Destroys context and frees all GPU and pinned host memory.
 */
void serrex_cuda_swarm_destroy(CudaSwarmContext* ctx);

#ifdef __cplusplus
}
#endif

#endif // SERREX_CUDA_SWARM_H
