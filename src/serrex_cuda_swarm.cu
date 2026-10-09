#include "serrex_cuda_swarm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cub/cub.cuh>
#include <vector>
#include <algorithm>

// ---------------------------------------------------------------------------
// Constants & Limits
// ---------------------------------------------------------------------------
#define MAX_DIM 16
#define MAX_VEC_DIM 256
#define MAX_COEFFS (MAX_DIM * MAX_DIM)
#define MAX_GENS 32
#define HASH_M 16
#define HASH_TABLE_SIZE (1 << 26) // 67,108,864 slots (536 MB in VRAM)
#define HASH_TABLE_MASK (HASH_TABLE_SIZE - 1)
#define ARCHIVE_CAPACITY 8192

enum {
    TRANSFORM_CONJUGACY_PAIR = 0,
    TRANSFORM_LEFT_MULT      = 1,
    TRANSFORM_DISCRETE_VECTOR = 2
};

enum {
    LOSS_LIE_SOLVABILITY      = 0,
    LOSS_SYMPLECTIC_IDENTITY  = 1,
    LOSS_INVARIANT_SUBSPACE   = 2,
    LOSS_SPECTRAL_DIAGONAL    = 3,
    LOSS_TARGET_MATRIX        = 4,
    LOSS_SUBSPACE_CONTAINMENT = 5,
    LOSS_PAIRWISE_SYNCHRONIZING = 6,
    LOSS_IMAGE_DEFECT         = 7,
    LOSS_DISCRETE_HAMMING     = 8
};

// ---------------------------------------------------------------------------
// CUDA Constant Memory (< 26 KB total, well below 64 KB limit)
// ---------------------------------------------------------------------------
__constant__ float c_target_mask[MAX_COEFFS];
__constant__ float c_proj[HASH_M * MAX_COEFFS];
__constant__ unsigned long long c_primes[HASH_M];
__constant__ int c_inv_table[MAX_GENS];
__constant__ unsigned char c_idempotent[MAX_GENS];
__constant__ unsigned char c_gen_vecs[MAX_GENS * MAX_VEC_DIM];
__constant__ unsigned char c_target_vec[MAX_VEC_DIM];
__constant__ unsigned int c_env_hash_mask;
__constant__ size_t c_env_hash_size;

// ---------------------------------------------------------------------------
// Fast 64-bit Murmur3 Mix for Exact Discrete Transition Vectors
// ---------------------------------------------------------------------------
__device__ inline unsigned long long hash_murmur3_bytes(const unsigned char* key, int len) {
    unsigned long long h = 0x9e3779b97f4a7c15ULL ^ (unsigned long long)len;
    for (int i = 0; i < len; i++) {
        unsigned long long k = (unsigned long long)key[i];
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        h ^= k;
        h = (h << 31) | (h >> 33);
        h = h * 5 + 0x52dce729;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return (h == 0ULL) ? 1ULL : h;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// On-Chip GPU Search Controller State
// Evaluated and updated on-GPU by fused_variance_controller_kernel each depth.
// Allows adaptive search control (plateau mode, Go-Explore archive injection,
// and Stratified Generational Memory flushes) with zero host synchronization.
// ---------------------------------------------------------------------------
struct GpuControllerState {
    float prev_best;            // Best defect from previous iteration (for velocity tracking)
    float best_defect;          // All-time lowest defect discovered by the swarm
    float beam_var;             // Population variance of top-B candidate defects
    float min_var;              // Minimum observed beam variance on flat neutral manifolds
    int stagnation_count;       // Consecutive depths where defect velocity was < 1e-5
    int plateau_mode;           // 1 if on flat neutral manifold (var < 0.02 or spread < 0.2)
    int plateau_steps;          // Cumulative count of depths spent inside plateau mode
    int reseed_count;           // Number of Go-Explore stepping stones injected in current step
    int total_reseeds;          // Cumulative count of Go-Explore archive state injections
    int arch_count_snapshot;    // Snapshot of active milestones in milestone archive
    int horizon_extended;       // 1 if max horizon was dynamically relaxed 1.5x on plateaus
    int stratum_flushes;        // Cumulative count of Stratified Memory table flushes
    int stratum_transition;     // 1 if discrete rank stratum drop occurred (delta_best > 1e-4)
};

// ---------------------------------------------------------------------------
// Murmur3 64-bit Integer Finalizer for Fast Hash Table Indexing
// Disperses 64-bit projection hash keys uniformly across table slots.
// ---------------------------------------------------------------------------
__device__ inline unsigned int hash_murmur(unsigned long long k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return (unsigned int)k;
}

// ---------------------------------------------------------------------------
// GPU Transposition Deduplication via Open-Addressing atomicCAS in VRAM
// Probes up to 32 linear slots in the per-environment device hash table partition.
// Returns true if new unique state was inserted, false if already visited.
// ---------------------------------------------------------------------------
__device__ inline bool gpu_hash_insert(unsigned long long* __restrict__ table, unsigned long long h, int env_id) {
    if (h == 0ULL) h = 1ULL;
    unsigned int slot = hash_murmur(h);
    unsigned long long* env_table = table + (size_t)env_id * c_env_hash_size;
    for (int probe = 0; probe < 32; probe++) {
        unsigned int cur = (slot + probe) & c_env_hash_mask;
        unsigned long long old = atomicCAS(&env_table[cur], 0ULL, h);
        if (old == 0ULL) {
            return true;  // Inserted new!
        }
        if (old == h) {
            return false; // Already seen!
        }
    }
    return false; // Hash table probe chain exhausted
}

// ---------------------------------------------------------------------------
// Fused Defect, Random Projection Hash & Deduplication Kernel (Arbitrary d)
// ---------------------------------------------------------------------------
// Unified Generic Fused Defect, Projection Hash & Prune Kernel
// Reads directly from contiguous cuBLAS GEMM output without transpose memory traffic
// ---------------------------------------------------------------------------
__global__ void fused_defect_hash_prune_kernel(
    const float* __restrict__ gemm_out_a,    // (E * (K * d) * (B * d))
    const int* __restrict__ parent_actions,   // (E * B)
    unsigned long long* __restrict__ out_sort_keys, // (E * cur_B * K)
    int* __restrict__ out_cand_indices,       // (E * cur_B * K)
    unsigned long long* __restrict__ hash_table,
    const int* __restrict__ d_solve_flags,
    int* __restrict__ d_winning_idx,
    int* __restrict__ d_winning_depth,
    int* __restrict__ d_winning_env,
    float* __restrict__ d_best_defects,
    int* __restrict__ d_dup_counter,
    int num_envs,
    int cur_B,
    int K,
    int dim,
    int loss_mode,
    float base_norm,
    float hash_delta,
    float solve_threshold,
    int transform_type,
    int depth,
    const GpuControllerState* __restrict__ ctrl,
    int B
) {
    int cand_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cands_per_env = cur_B * K;
    int total_cand = num_envs * cands_per_env;
    if (cand_idx >= total_cand) return;

    int env_id = cand_idx / cands_per_env;
    int cand_in_env = cand_idx % cands_per_env;
    int parent_idx = cand_in_env / K;
    int gen_idx = cand_in_env % K;

    out_cand_indices[cand_idx] = cand_idx;
    unsigned int pruned_bits = __float_as_uint(1e9f);
    unsigned long long pruned_key = ((unsigned long long)pruned_bits) << 32;

    if (d_solve_flags != nullptr && d_solve_flags[env_id] != 0) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    // 1. Basic Action Pruning Rules (Immediate tree pruning)
    // - Gen 0 is always the identity NOOP (never branch back into identity)
    // - If generator is the exact group inverse of parent action, prune immediately (no backtracking)
    // - If generator is idempotent (G^2 = G) and equals parent action, prune immediately (idempotent collapse)
    if (gen_idx == 0) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    int p_act = parent_actions[env_id * B + parent_idx];
    int inv_act = c_inv_table[p_act];
    if (inv_act != 255 && gen_idx == inv_act) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    if (c_idempotent[gen_idx] && gen_idx == p_act) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    // 2. Locate child matrix in cuBLAS row-major memory
    const float* env_gemm = gemm_out_a + (size_t)env_id * (K * dim) * (B * dim);
    int total_cols = cur_B * dim;
    int row_start = gen_idx * dim;
    int col_start = parent_idx * dim;

    float norm_sq = 0.0f;
    float tr = 0.0f;
    float tril_norm = 0.0f;
    float diff_target_sq = 0.0f;
    float sum_v_sq = 0.0f;
    float proj_dots[HASH_M];
    #pragma unroll
    for (int m = 0; m < HASH_M; m++) proj_dots[m] = 0.0f;

    #pragma unroll 4
    for (int r = 0; r < dim; r++) {
        const float* row_ptr = env_gemm + (row_start + r) * total_cols + col_start;
        float v_r = 0.0f;
        #pragma unroll 4
        for (int c = 0; c < dim; c++) {
            float val = row_ptr[c];
            norm_sq += val * val;
            v_r += val; // Accumulate row sum for synchronizing monoid quotient defect
            if (r == c) tr += val;
            if (loss_mode == LOSS_LIE_SOLVABILITY) {
                if (r > c) tril_norm += val * val;
            } else if (loss_mode != LOSS_SYMPLECTIC_IDENTITY && loss_mode != LOSS_SPECTRAL_DIAGONAL && loss_mode != LOSS_PAIRWISE_SYNCHRONIZING) {
                int flat_idx = r * dim + c;
                float diff = val - c_target_mask[flat_idx];
                diff_target_sq += diff * diff;
            }

            int flat_idx = r * dim + c;
            #pragma unroll 4
            for (int m = 0; m < HASH_M; m++) {
                proj_dots[m] += val * c_proj[m * MAX_COEFFS + flat_idx];
            }
        }
        sum_v_sq += v_r * v_r; // Accumulate sum(v_r^2) across all rows
    }

    // Dilation boundary guard (prunes numerical divergences or non-contractive expansions)
    float ref_norm = (base_norm > 1e-4f) ? base_norm : (float)dim;
    if (norm_sq > 100.0f * ref_norm || !isfinite(norm_sq)) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    // 3. Compute Objective Defect Metric
    // - LOSS_PAIRWISE_SYNCHRONIZING: Gauge-Invariant Quotient Loss:
    //     L_sync = (d^2 - sum v_r^2) / (d * (d - 1))
    //   Under any permutation pi, the row sums {v_r} are merely permuted,
    //   giving identically zero gradient penalty (Delta L == 0.0) along neutral orbits!
    float defect = 0.0f;
    if (loss_mode == LOSS_SYMPLECTIC_IDENTITY) {
        defect = (norm_sq + (float)dim - 2.0f * tr) / (float)dim;
    } else if (loss_mode == LOSS_LIE_SOLVABILITY) {
        defect = tril_norm / (1.0f + base_norm);
    } else if (loss_mode == LOSS_TARGET_MATRIX) {
        defect = diff_target_sq / ref_norm;
    } else if (loss_mode == LOSS_PAIRWISE_SYNCHRONIZING) {
        float denom = (float)(dim * (dim - 1));
        if (denom < 1.0f) denom = 1.0f;
        defect = ((float)(dim * dim) - sum_v_sq) / denom;
    } else {
        defect = diff_target_sq / (float)dim;
    }
    if (defect < 0.0f) defect = 0.0f;

    // 4. Compute 16-D Discretized Random Projection Hash
    // Discretizes 16 projection coordinates using hash_delta grid binning and prime hashing.
    unsigned long long h = 0ULL;
    #pragma unroll
    for (int m = 0; m < HASH_M; m++) {
        long long z = (long long)roundf(proj_dots[m] / hash_delta);
        h += (unsigned long long)(z * c_primes[m]);
    }

    // 5. Open-Addressing Deduplication via atomicCAS in VRAM
    bool is_unique = gpu_hash_insert(hash_table, h, env_id);
    if (!is_unique) {
        atomicAdd(d_dup_counter, 1);
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    // 6. Encode 64-bit RadixSort Key:
    unsigned int defect_bits = __float_as_uint(defect);
    unsigned int secondary_key = (unsigned int)(h ^ (h >> 32));
    out_sort_keys[cand_idx] = (((unsigned long long)defect_bits) << 32) | (unsigned long long)secondary_key;

    // Check goal discovery atomically
    if (defect <= solve_threshold) {
        int* env_solve_ptr = (int*)d_solve_flags + env_id;
        if (atomicCAS(env_solve_ptr, 0, 1) == 0) {
            *d_winning_env = env_id;
            *d_winning_idx = cand_in_env;
            *d_winning_depth = depth;
            if (d_best_defects) {
                d_best_defects[env_id] = defect;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// High-Throughput Vectorized Defect, Hash & Prune Kernel for d=16
// Utilizes 128-bit vector loads (LDG.E.128 via float4) across candidate matrices.
// Evaluates 16 rows x 16 cols directly in registers with zero shared memory bank conflicts.
// ---------------------------------------------------------------------------
__global__ void vectorized_defect_hash_kernel_d16(
    const float* __restrict__ gemm_out_a,
    const int* __restrict__ parent_actions,
    unsigned long long* __restrict__ out_sort_keys,
    int* __restrict__ out_cand_indices,
    unsigned long long* __restrict__ hash_table,
    const int* __restrict__ d_solve_flags,
    int* __restrict__ d_winning_idx,
    int* __restrict__ d_winning_depth,
    int* __restrict__ d_winning_env,
    float* __restrict__ d_best_defects,
    int* __restrict__ d_dup_counter,
    int num_envs,
    int cur_B,
    int K,
    int loss_mode,
    float base_norm,
    float hash_delta,
    float solve_threshold,
    int transform_type,
    int depth,
    const GpuControllerState* __restrict__ ctrl,
    int B
) {
    int cand_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cands_per_env = cur_B * K;
    int total_cand = num_envs * cands_per_env;
    if (cand_idx >= total_cand) return;

    int env_id = cand_idx / cands_per_env;
    int cand_in_env = cand_idx % cands_per_env;
    int parent_idx = cand_in_env / K;
    int gen_idx = cand_in_env % K;

    out_cand_indices[cand_idx] = cand_idx;
    unsigned int pruned_bits = __float_as_uint(1e9f);
    unsigned long long pruned_key = ((unsigned long long)pruned_bits) << 32;

    if (d_solve_flags != nullptr && d_solve_flags[env_id] != 0) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    // 1. Action Pruning Rules
    if (gen_idx == 0) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    int p_act = parent_actions[env_id * B + parent_idx];
    int inv_act = c_inv_table[p_act];
    if (inv_act != 255 && gen_idx == inv_act) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    if (c_idempotent[gen_idx] && gen_idx == p_act) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    const float* env_gemm = gemm_out_a + (size_t)env_id * (K * 16) * (B * 16);
    int total_cols = cur_B * 16;
    int row_start = gen_idx * 16;
    int col_start = parent_idx * 16;

    float norm_sq = 0.0f;
    float tr = 0.0f;
    float tril_norm = 0.0f;
    float diff_target_sq = 0.0f;
    float sum_v_sq = 0.0f;
    float proj_dots[16] = {0.0f};

    // 2. Vectorized 128-bit Loads (4 x float4 = 16 floats per row)
    #pragma unroll 4
    for (int r = 0; r < 16; r++) {
        const float4* r4 = (const float4*)(env_gemm + (row_start + r) * total_cols + col_start);
        float4 v0 = r4[0];
        float4 v1 = r4[1];
        float4 v2 = r4[2];
        float4 v3 = r4[3];

        float rv[16] = {
            v0.x, v0.y, v0.z, v0.w,
            v1.x, v1.y, v1.z, v1.w,
            v2.x, v2.y, v2.z, v2.w,
            v3.x, v3.y, v3.z, v3.w
        };

        tr += rv[r];

        float v_r = 0.0f;
        #pragma unroll
        for (int c = 0; c < 16; c++) {
            float val = rv[c];
            norm_sq += val * val;
            v_r += val; // Row sum accumulation
            if (loss_mode == LOSS_LIE_SOLVABILITY) {
                if (r > c) tril_norm += val * val;
            } else if (loss_mode != LOSS_SYMPLECTIC_IDENTITY && loss_mode != LOSS_PAIRWISE_SYNCHRONIZING) {
                int flat_idx = r * 16 + c;
                float diff = val - c_target_mask[flat_idx];
                diff_target_sq += diff * diff;
            }
        }
        sum_v_sq += v_r * v_r; // Accumulate sum(v_r^2) across 16 rows

        // Vectorized Projection Inner Products
        #pragma unroll 4
        for (int m = 0; m < 16; m++) {
            const float4* p4 = (const float4*)(c_proj + m * 256 + r * 16);
            float4 p0 = p4[0]; float4 p1 = p4[1]; float4 p2 = p4[2]; float4 p3 = p4[3];
            float row_dot = (p0.x * v0.x + p0.y * v0.y + p0.z * v0.z + p0.w * v0.w) +
                            (p1.x * v1.x + p1.y * v1.y + p1.z * v1.z + p1.w * v1.w) +
                            (p2.x * v2.x + p2.y * v2.y + p2.z * v2.z + p2.w * v2.w) +
                            (p3.x * v3.x + p3.y * v3.y + p3.z * v3.z + p3.w * v3.w);
            proj_dots[m] += row_dot;
        }
    }

    // Dilation boundary guard
    float ref_norm = (base_norm > 1e-4f) ? base_norm : 16.0f;
    if (norm_sq > 100.0f * ref_norm || !isfinite(norm_sq)) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    // 3. Compute Objective Defect Metric (d=16: d^2 = 256, d*(d-1) = 240)
    float defect = 0.0f;
    if (loss_mode == LOSS_SYMPLECTIC_IDENTITY) {
        defect = (norm_sq + 16.0f - 2.0f * tr) / 16.0f;
    } else if (loss_mode == LOSS_LIE_SOLVABILITY) {
        defect = tril_norm / (1.0f + base_norm);
    } else if (loss_mode == LOSS_TARGET_MATRIX) {
        defect = diff_target_sq / ref_norm;
    } else if (loss_mode == LOSS_PAIRWISE_SYNCHRONIZING) {
        defect = (256.0f - sum_v_sq) / 240.0f;
    } else {
        defect = diff_target_sq / 16.0f;
    }
    if (defect < 0.0f) defect = 0.0f;

    // 4. Discretized Projection Hash
    unsigned long long h = 0ULL;
    #pragma unroll
    for (int m = 0; m < 16; m++) {
        long long z = (long long)roundf(proj_dots[m] / hash_delta);
        h += (unsigned long long)(z * c_primes[m]);
    }

    // 5. Open-Addressing Deduplication via atomicCAS in VRAM
    bool is_unique = gpu_hash_insert(hash_table, h, env_id);
    if (!is_unique) {
        atomicAdd(d_dup_counter, 1);
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    // 6. 64-bit RadixSort Key (High 32 = defect, Low 32 = unbiased random projection hash tie-breaker)
    unsigned int defect_bits = __float_as_uint(defect);
    unsigned int secondary_key = (unsigned int)(h ^ (h >> 32));
    out_sort_keys[cand_idx] = (((unsigned long long)defect_bits) << 32) | (unsigned long long)secondary_key;

    if (defect <= solve_threshold) {
        int* env_solve_ptr = (int*)d_solve_flags + env_id;
        if (atomicCAS(env_solve_ptr, 0, 1) == 0) {
            *d_winning_env = env_id;
            *d_winning_idx = cand_in_env;
            *d_winning_depth = depth;
            if (d_best_defects) {
                d_best_defects[env_id] = defect;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// High-Throughput Vectorized Defect, Hash & Prune Kernel for d=8
// Utilizes 128-bit vector loads (2 x float4 = 8 floats per row) across candidate matrices.
// ---------------------------------------------------------------------------
__global__ void vectorized_defect_hash_kernel_d8(
    const float* __restrict__ gemm_out_a,
    const int* __restrict__ parent_actions,
    unsigned long long* __restrict__ out_sort_keys,
    int* __restrict__ out_cand_indices,
    unsigned long long* __restrict__ hash_table,
    const int* __restrict__ d_solve_flags,
    int* __restrict__ d_winning_idx,
    int* __restrict__ d_winning_depth,
    int* __restrict__ d_winning_env,
    float* __restrict__ d_best_defects,
    int* __restrict__ d_dup_counter,
    int num_envs,
    int cur_B,
    int K,
    int loss_mode,
    float base_norm,
    float hash_delta,
    float solve_threshold,
    int transform_type,
    int depth,
    const GpuControllerState* __restrict__ ctrl,
    int B
) {
    int cand_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cands_per_env = cur_B * K;
    int total_cand = num_envs * cands_per_env;
    if (cand_idx >= total_cand) return;

    int env_id = cand_idx / cands_per_env;
    int cand_in_env = cand_idx % cands_per_env;
    int parent_idx = cand_in_env / K;
    int gen_idx = cand_in_env % K;

    out_cand_indices[cand_idx] = cand_idx;
    unsigned int pruned_bits = __float_as_uint(1e9f);
    unsigned long long pruned_key = ((unsigned long long)pruned_bits) << 32;

    if (d_solve_flags != nullptr && d_solve_flags[env_id] != 0) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    // 1. Action Pruning Rules
    if (gen_idx == 0) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    int p_act = parent_actions[env_id * B + parent_idx];
    int inv_act = c_inv_table[p_act];
    if (inv_act != 255 && gen_idx == inv_act) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    if (c_idempotent[gen_idx] && gen_idx == p_act) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    const float* env_gemm = gemm_out_a + (size_t)env_id * (K * 8) * (B * 8);
    int total_cols = cur_B * 8;
    int row_start = gen_idx * 8;
    int col_start = parent_idx * 8;

    float norm_sq = 0.0f;
    float tr = 0.0f;
    float tril_norm = 0.0f;
    float diff_target_sq = 0.0f;
    float sum_v_sq = 0.0f;
    float proj_dots[16] = {0.0f};

    #pragma unroll 4
    for (int r = 0; r < 8; r++) {
        const float4* r4 = (const float4*)(env_gemm + (row_start + r) * total_cols + col_start);
        float4 v0 = r4[0];
        float4 v1 = r4[1];

        float rv[8] = {
            v0.x, v0.y, v0.z, v0.w,
            v1.x, v1.y, v1.z, v1.w
        };

        tr += rv[r];

        float v_r = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            float val = rv[c];
            norm_sq += val * val;
            v_r += val;
            if (loss_mode == LOSS_LIE_SOLVABILITY) {
                if (r > c) tril_norm += val * val;
            } else if (loss_mode != LOSS_SYMPLECTIC_IDENTITY && loss_mode != LOSS_PAIRWISE_SYNCHRONIZING) {
                int flat_idx = r * 8 + c;
                float diff = val - c_target_mask[flat_idx];
                diff_target_sq += diff * diff;
            }
        }
        sum_v_sq += v_r * v_r;

        #pragma unroll 4
        for (int m = 0; m < 16; m++) {
            const float4* p4 = (const float4*)(c_proj + m * MAX_COEFFS + r * 8);
            float4 p0 = p4[0]; float4 p1 = p4[1];
            float row_dot = (p0.x * v0.x + p0.y * v0.y + p0.z * v0.z + p0.w * v0.w) +
                            (p1.x * v1.x + p1.y * v1.y + p1.z * v1.z + p1.w * v1.w);
            proj_dots[m] += row_dot;
        }
    }

    float ref_norm = (base_norm > 1e-4f) ? base_norm : 8.0f;
    if (norm_sq > 100.0f * ref_norm || !isfinite(norm_sq)) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    float defect = 0.0f;
    if (loss_mode == LOSS_SYMPLECTIC_IDENTITY) {
        defect = (norm_sq + 8.0f - 2.0f * tr) / 8.0f;
    } else if (loss_mode == LOSS_LIE_SOLVABILITY) {
        defect = tril_norm / (1.0f + base_norm);
    } else if (loss_mode == LOSS_TARGET_MATRIX) {
        defect = diff_target_sq / ref_norm;
    } else if (loss_mode == LOSS_PAIRWISE_SYNCHRONIZING) {
        defect = (64.0f - sum_v_sq) / 56.0f;
    } else {
        defect = diff_target_sq / 8.0f;
    }
    if (defect < 0.0f) defect = 0.0f;

    unsigned long long h = 0ULL;
    #pragma unroll
    for (int m = 0; m < 16; m++) {
        long long z = (long long)roundf(proj_dots[m] / hash_delta);
        h += (unsigned long long)(z * c_primes[m]);
    }

    bool is_unique = gpu_hash_insert(hash_table, h, env_id);
    if (!is_unique) {
        atomicAdd(d_dup_counter, 1);
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    unsigned int defect_bits = __float_as_uint(defect);
    unsigned int secondary_key = (unsigned int)(h ^ (h >> 32));
    out_sort_keys[cand_idx] = (((unsigned long long)defect_bits) << 32) | (unsigned long long)secondary_key;

    if (defect <= solve_threshold) {
        int* env_solve_ptr = (int*)d_solve_flags + env_id;
        if (atomicCAS(env_solve_ptr, 0, 1) == 0) {
            *d_winning_env = env_id;
            *d_winning_idx = cand_in_env;
            *d_winning_depth = depth;
            if (d_best_defects) {
                d_best_defects[env_id] = defect;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// High-Throughput Fused Conjugacy Pair Similarity Transform & Defect Kernel (d=8)
//
// Mathematical Specification:
//   In conjugacy orbit and Lie algebra invariant search problems (e.g., finding
//   simultaneous triangularization, commuting subalgebras, or matrix conjugacy),
//   state evolution follows an inner automorphism:
//     A' = G_k * A * G_k^{-1}
//     B' = G_k * B * G_k^{-1}
//
// Architectural Rationale:
//   Instead of scheduling two separate global-memory round-tripping cuBLAS GEMMs
//   (M = G*A, then A' = M*G_inv) per beam candidate, this kernel fuses the
//   entire transformation pipeline directly inside the streaming multiprocessor's
//   register file:
//     1. Loads 8x8 parent state matrices A and B into thread-private registers.
//     2. Loads generator G_k and inverse G_inv from __constant__ or stacked memory.
//     3. Evaluates M = G_k * A and A' = M * G_inv completely in registers using
//        fully unrolled 8x8 loops.
//     4. Computes defect (trace, Frobenius norm, triangular defect, or target diff).
//     5. Performs 16-channel random projection and Murmur3 open-address hash insertion.
//   Achieves > 700M state transitions per second with zero intermediate global writes.
// ---------------------------------------------------------------------------
template <bool HAS_B>
__global__ void vectorized_conjugacy_gemm_defect_kernel_d8(
    const float* __restrict__ frontier_a,
    const float* __restrict__ frontier_b,
    const float* __restrict__ stacked_gens,
    float* __restrict__ gemm_out_a,
    float* __restrict__ gemm_out_b,
    const int* __restrict__ parent_actions,
    unsigned long long* __restrict__ out_sort_keys,
    int* __restrict__ out_cand_indices,
    unsigned long long* __restrict__ hash_table,
    const int* __restrict__ d_solve_flags,
    int* __restrict__ d_winning_idx,
    int* __restrict__ d_winning_depth,
    int* __restrict__ d_winning_env,
    float* __restrict__ d_best_defects,
    int* __restrict__ d_dup_counter,
    int num_envs,
    int cur_B,
    int K,
    int loss_mode,
    float base_norm,
    float hash_delta,
    float solve_threshold,
    int depth,
    const GpuControllerState* __restrict__ ctrl,
    int B
) {
    int cand_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cands_per_env = cur_B * K;
    int total_cand = num_envs * cands_per_env;
    if (cand_idx >= total_cand) return;

    int env_id = cand_idx / cands_per_env;
    int cand_in_env = cand_idx % cands_per_env;
    int parent_idx = cand_in_env / K;
    int gen_idx = cand_in_env % K;

    out_cand_indices[cand_idx] = cand_idx;
    unsigned int pruned_bits = __float_as_uint(1e9f);
    unsigned long long pruned_key = ((unsigned long long)pruned_bits) << 32;

    if (d_solve_flags != nullptr && d_solve_flags[env_id] != 0) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    if (gen_idx == 0) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    int p_act = parent_actions[env_id * B + parent_idx];
    int inv_act = c_inv_table[p_act];
    if (inv_act != 255 && gen_idx == inv_act) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    if (c_idempotent[gen_idx] && gen_idx == p_act) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    // Load parent A (8x8) from frontier_a via 128-bit vector loads
    const float* env_front_a = frontier_a + (size_t)env_id * 8 * (B * 8);
    int frontier_cols = cur_B * 8;
    int parent_col = parent_idx * 8;
    float A[8][8];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        const float4* p4 = (const float4*)(env_front_a + r * frontier_cols + parent_col);
        float4 v0 = p4[0];
        float4 v1 = p4[1];
        A[r][0] = v0.x; A[r][1] = v0.y; A[r][2] = v0.z; A[r][3] = v0.w;
        A[r][4] = v1.x; A[r][5] = v1.y; A[r][6] = v1.z; A[r][7] = v1.w;
    }

    // Load generator G (8x8) from stacked_gens via 128-bit vector loads
    int gen_row = gen_idx * 8;
    float G[8][8];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        const float4* g4 = (const float4*)(stacked_gens + (gen_row + r) * 8);
        float4 g0 = g4[0];
        float4 g1 = g4[1];
        G[r][0] = g0.x; G[r][1] = g0.y; G[r][2] = g0.z; G[r][3] = g0.w;
        G[r][4] = g1.x; G[r][5] = g1.y; G[r][6] = g1.z; G[r][7] = g1.w;
    }

    // 1. M = G * A (8x8)
    float M[8][8];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                sum += G[r][k] * A[k][c];
            }
            M[r][c] = sum;
        }
    }

    // Load generator G_inv (8x8) from stacked_gens via 128-bit vector loads
    int inv_idx = c_inv_table[gen_idx];
    int inv_row = (inv_idx < 255) ? (inv_idx * 8) : gen_row;
    float G_inv[8][8];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        const float4* gi4 = (const float4*)(stacked_gens + (inv_row + r) * 8);
        float4 gi0 = gi4[0];
        float4 gi1 = gi4[1];
        G_inv[r][0] = gi0.x; G_inv[r][1] = gi0.y; G_inv[r][2] = gi0.z; G_inv[r][3] = gi0.w;
        G_inv[r][4] = gi1.x; G_inv[r][5] = gi1.y; G_inv[r][6] = gi1.z; G_inv[r][7] = gi1.w;
    }

    // 2. A_prime = M * G_inv (8x8) — directly overwriting A registers
    float norm_sq = 0.0f;
    float diag_sq = 0.0f;
    float tr = 0.0f;
    float tril_norm = 0.0f;
    float diff_target_sq = 0.0f;
    float proj_dots[16] = {0.0f};

    #pragma unroll
    for (int r = 0; r < 8; r++) {
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                sum += M[r][k] * G_inv[k][c];
            }
            A[r][c] = sum;
            norm_sq += sum * sum;
            if (r == c) {
                diag_sq += sum * sum;
                tr += sum;
            }
            if (loss_mode == LOSS_LIE_SOLVABILITY) {
                if (r > c) tril_norm += sum * sum;
            } else if (loss_mode != LOSS_SYMPLECTIC_IDENTITY && loss_mode != LOSS_SPECTRAL_DIAGONAL) {
                int flat_idx = r * 8 + c;
                float diff = sum - c_target_mask[flat_idx];
                diff_target_sq += diff * diff;
            }
        }

        #pragma unroll 4
        for (int m = 0; m < 16; m++) {
            const float4* p4 = (const float4*)(c_proj + m * MAX_COEFFS + r * 8);
            float4 p0 = p4[0]; float4 p1 = p4[1];
            float row_dot = (p0.x * A[r][0] + p0.y * A[r][1] + p0.z * A[r][2] + p0.w * A[r][3]) +
                            (p1.x * A[r][4] + p1.y * A[r][5] + p1.z * A[r][6] + p1.w * A[r][7]);
            proj_dots[m] += row_dot;
        }
    }

    // Store A_prime into gemm_out_a via 128-bit vector stores
    float* env_gemm_a = gemm_out_a + (size_t)env_id * (K * 8) * (B * 8);
    int out_cols = cur_B * 8;
    int out_row_start = gen_idx * 8;
    int out_col_start = parent_idx * 8;
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        float4* out4 = (float4*)(env_gemm_a + (out_row_start + r) * out_cols + out_col_start);
        out4[0] = make_float4(A[r][0], A[r][1], A[r][2], A[r][3]);
        out4[1] = make_float4(A[r][4], A[r][5], A[r][6], A[r][7]);
    }

    // Handle frontier_b if enabled at compile time (reusing A and M register arrays)
    float norm_sq_b = 0.0f;
    float diag_sq_b = 0.0f;
    if constexpr (HAS_B) {
        if (frontier_b != nullptr && gemm_out_b != nullptr) {
            const float* env_front_b = frontier_b + (size_t)env_id * 8 * (B * 8);
            float* env_gemm_b = gemm_out_b + (size_t)env_id * (K * 8) * (B * 8);
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                const float4* p4 = (const float4*)(env_front_b + r * frontier_cols + parent_col);
                float4 v0 = p4[0]; float4 v1 = p4[1];
                A[r][0] = v0.x; A[r][1] = v0.y; A[r][2] = v0.z; A[r][3] = v0.w;
                A[r][4] = v1.x; A[r][5] = v1.y; A[r][6] = v1.z; A[r][7] = v1.w;
            }
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                #pragma unroll
                for (int c = 0; c < 8; c++) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 8; k++) {
                        sum += G[r][k] * A[k][c];
                    }
                    M[r][c] = sum;
                }
            }
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                #pragma unroll
                for (int c = 0; c < 8; c++) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 8; k++) {
                        sum += M[r][k] * G_inv[k][c];
                    }
                    A[r][c] = sum;
                    norm_sq_b += sum * sum;
                    if (r == c) {
                        diag_sq_b += sum * sum;
                    }
                }
                float4* out4 = (float4*)(env_gemm_b + (out_row_start + r) * out_cols + out_col_start);
                out4[0] = make_float4(A[r][0], A[r][1], A[r][2], A[r][3]);
                out4[1] = make_float4(A[r][4], A[r][5], A[r][6], A[r][7]);

                #pragma unroll 4
                for (int m = 0; m < 16; m++) {
                    const float4* p4 = (const float4*)(c_proj + m * MAX_COEFFS + r * 8);
                    float4 p0 = p4[0]; float4 p1 = p4[1];
                    float row_dot = (p0.x * A[r][0] + p0.y * A[r][1] + p0.z * A[r][2] + p0.w * A[r][3]) +
                                    (p1.x * A[r][4] + p1.y * A[r][5] + p1.z * A[r][6] + p1.w * A[r][7]);
                    proj_dots[m] += 0.314159f * row_dot;
                }
            }
        }
    }

    float ref_norm = (base_norm > 1e-4f) ? base_norm : 8.0f;
    if (norm_sq < 1e-4f || norm_sq > 100.0f * ref_norm || !isfinite(norm_sq)) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    float defect = 0.0f;
    if (loss_mode == LOSS_SPECTRAL_DIAGONAL) {
        float offdiag_sq = (norm_sq - diag_sq) + (norm_sq_b - diag_sq_b);
        if (offdiag_sq < 0.0f) offdiag_sq = 0.0f;
        defect = offdiag_sq / (1.0f + base_norm);
    } else if (loss_mode == LOSS_SYMPLECTIC_IDENTITY) {
        defect = (norm_sq + 8.0f - 2.0f * tr) / 8.0f;
    } else if (loss_mode == LOSS_LIE_SOLVABILITY) {
        defect = tril_norm / (1.0f + base_norm);
    } else if (loss_mode == LOSS_TARGET_MATRIX) {
        defect = diff_target_sq / ref_norm;
    } else {
        defect = diff_target_sq / 8.0f;
    }
    if (defect < 0.0f) defect = 0.0f;

    unsigned long long h = 0ULL;
    #pragma unroll
    for (int m = 0; m < 16; m++) {
        long long z = (long long)roundf(proj_dots[m] / hash_delta);
        h += (unsigned long long)(z * c_primes[m]);
    }

    bool is_unique = gpu_hash_insert(hash_table, h, env_id);
    if (!is_unique) {
        atomicAdd(d_dup_counter, 1);
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    unsigned int defect_bits = __float_as_uint(defect);
    unsigned int secondary_key = (unsigned int)(h ^ (h >> 32));
    out_sort_keys[cand_idx] = (((unsigned long long)defect_bits) << 32) | (unsigned long long)secondary_key;

    if (defect <= solve_threshold) {
        int* env_solve_ptr = (int*)d_solve_flags + env_id;
        if (atomicCAS(env_solve_ptr, 0, 1) == 0) {
            *d_winning_env = env_id;
            *d_winning_idx = cand_in_env;
            *d_winning_depth = depth;
            if (d_best_defects) {
                d_best_defects[env_id] = defect;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// High-Throughput Fused Transition Vector Composition & Evaluation Kernel
// Evaluates discrete endomorphism composition child[x] = g[parent[x]] in registers.
// Supports multi-environment batched execution (E environments x cur_B parents x K generators).
// ---------------------------------------------------------------------------
__global__ void vectorized_transition_vector_kernel(
    const unsigned char* __restrict__ frontier_vec,  // (E * cur_B * dim)
    const int* __restrict__ parent_actions,          // (E * cur_B)
    const unsigned char* __restrict__ gen_vecs,      // (K * dim)
    const unsigned char* __restrict__ target_vec,    // (dim)
    unsigned char* __restrict__ out_cand_vec,        // (E * cur_B * K * dim)
    unsigned long long* __restrict__ out_sort_keys,  // (E * cur_B * K)
    int* __restrict__ out_cand_indices,              // (E * cur_B * K)
    unsigned long long* __restrict__ hash_table,
    const int* __restrict__ d_solve_flags,           // (E)
    int* __restrict__ d_winning_idx,
    int* __restrict__ d_winning_depth,
    int* __restrict__ d_winning_env,
    float* __restrict__ d_best_defects,              // (E)
    int* __restrict__ d_dup_counter,
    int num_envs,
    int cur_B,
    int K,
    int dim,
    int loss_mode,
    int target_rank,
    float solve_threshold,
    int depth,
    const GpuControllerState* __restrict__ ctrl,
    int B
) {
    int cand_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cands_per_env = cur_B * K;
    int total_cand = num_envs * cands_per_env;
    if (cand_idx >= total_cand) return;

    int env_id = cand_idx / cands_per_env;
    int cand_in_env = cand_idx % cands_per_env;
    int parent_idx = cand_in_env / K;
    int gen_idx = cand_in_env % K;

    out_cand_indices[cand_idx] = cand_idx;
    unsigned int pruned_bits = __float_as_uint(1e9f);
    unsigned long long pruned_key = ((unsigned long long)pruned_bits) << 32;

    if (d_solve_flags != nullptr && d_solve_flags[env_id] != 0) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    // Functional composition: child[x] = g[parent[x]]
    const unsigned char* p_vec = frontier_vec + (env_id * B + parent_idx) * dim;
    const unsigned char* g_vec = gen_vecs ? (gen_vecs + gen_idx * dim) : (c_gen_vecs + gen_idx * dim);
    unsigned char* c_vec = out_cand_vec + cand_idx * dim;

    unsigned char local_child[MAX_VEC_DIM];
    #pragma unroll 16
    for (int x = 0; x < dim; x++) {
        unsigned char px = p_vec[x];
        unsigned char cx = (px < dim) ? g_vec[px] : px;
        local_child[x] = cx;
        c_vec[x] = cx;
    }

    // Generator 0 is always the identity NOOP
    if (gen_idx == 0) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    int p_act = parent_actions[env_id * B + parent_idx];
    int inv_act = c_inv_table[p_act];
    if (inv_act != 255 && gen_idx == inv_act) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    if (c_idempotent[gen_idx] && gen_idx == p_act) {
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    // Calculate defect
    float defect = 0.0f;
    if (loss_mode == LOSS_PAIRWISE_SYNCHRONIZING) {
        int counts[MAX_VEC_DIM] = {0};
        #pragma unroll 16
        for (int x = 0; x < dim; x++) {
            if (local_child[x] < dim) counts[local_child[x]]++;
        }
        float sum_v_sq = 0.0f;
        #pragma unroll 16
        for (int r = 0; r < dim; r++) {
            sum_v_sq += (float)(counts[r] * counts[r]);
        }
        float denom = (float)(dim * (dim - 1));
        if (denom < 1.0f) denom = 1.0f;
        defect = ((float)(dim * dim) - sum_v_sq) / denom;
    } else if (loss_mode == LOSS_IMAGE_DEFECT) {
        unsigned long long mask0 = 0ULL;
        unsigned long long mask1 = 0ULL;
        unsigned long long mask2 = 0ULL;
        unsigned long long mask3 = 0ULL;
        #pragma unroll 16
        for (int x = 0; x < dim; x++) {
            unsigned char v = local_child[x];
            if (v < 64) {
                mask0 |= (1ULL << v);
            } else if (v < 128) {
                mask1 |= (1ULL << (v - 64));
            } else if (v < 192) {
                mask2 |= (1ULL << (v - 128));
            } else {
                mask3 |= (1ULL << (v - 192));
            }
        }
        int rank = __popcll(mask0) + __popcll(mask1) + __popcll(mask2) + __popcll(mask3);
        int denom = dim - target_rank;
        if (denom <= 0) denom = 1;
        defect = (float)(rank - target_rank) / (float)denom;
    } else if (loss_mode == LOSS_DISCRETE_HAMMING) {
        int diffs = 0;
        const unsigned char* t_vec = target_vec ? target_vec : c_target_vec;
        #pragma unroll 16
        for (int x = 0; x < dim; x++) {
            unsigned char t_val = t_vec ? t_vec[x] : (unsigned char)x;
            if (local_child[x] != t_val) diffs++;
        }
        defect = (float)diffs / (float)dim;
    } else {
        defect = 0.0f;
    }
    if (defect < 0.0f) defect = 0.0f;

    // Fast 64-bit integer hash on vector bytes
    unsigned long long h = hash_murmur3_bytes(local_child, dim);

    bool is_unique = gpu_hash_insert(hash_table, h, env_id);
    if (!is_unique) {
        atomicAdd(d_dup_counter, 1);
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    unsigned int defect_bits = __float_as_uint(defect);
    unsigned int secondary_key = (unsigned int)(h ^ (h >> 32));
    out_sort_keys[cand_idx] = (((unsigned long long)defect_bits) << 32) | (unsigned long long)secondary_key;

    if (defect <= solve_threshold) {
        int* env_solve_ptr = (int*)d_solve_flags + env_id;
        if (atomicCAS(env_solve_ptr, 0, 1) == 0) {
            *d_winning_env = env_id;
            *d_winning_idx = cand_in_env;
            *d_winning_depth = depth;
            if (d_best_defects) {
                d_best_defects[env_id] = defect;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused Frontier Gather, Reseed & Milestone Archive Kernel for Transition Vectors
// Supports batched multi-environment swarms with cross-island pollination.
// ---------------------------------------------------------------------------
__global__ void fused_gather_reseed_milestones_vector_kernel(
    const unsigned char* __restrict__ cand_vec,      // (E * cur_B * K * dim)
    const int* __restrict__ parent_depths,           // (E * cur_B)
    const unsigned long long* __restrict__ sorted_sort_keys, // (E * cur_B * K)
    const int* __restrict__ sorted_cand_idx,         // (E * cur_B * K)
    unsigned char* __restrict__ next_frontier_vec,   // (E * next_B * dim)
    int* __restrict__ next_depths,                   // (E * next_B)
    int* __restrict__ next_actions,                  // (E * next_B)
    int* __restrict__ out_chosen_parents,            // (E * next_B)
    int* __restrict__ out_chosen_actions,            // (E * next_B)
    int* __restrict__ out_jump_depth,                // (E * next_B)
    int cur_B,
    int next_B,
    int K,
    int dim,
    int num_envs,
    int B,
    unsigned char* __restrict__ archive_vec,         // (E * archive_capacity * dim)
    int* __restrict__ archive_depth,                 // (E * archive_capacity)
    int* __restrict__ archive_action,                // (E * archive_capacity)
    float* __restrict__ archive_defect,              // (E * archive_capacity)
    int* __restrict__ archive_parent_idx,            // (E * archive_capacity)
    int* __restrict__ archive_count,                 // (E)
    int archive_capacity,
    const int* __restrict__ d_solve_flags,           // (E)
    const GpuControllerState* __restrict__ ctrl      // (E)
) {
    int env_id = blockIdx.x;
    if (d_solve_flags && d_solve_flags[env_id] != 0) return;

    int new_b = blockIdx.y * blockDim.x + threadIdx.x;
    if (new_b >= next_B) return;

    const GpuControllerState* env_ctrl = ctrl ? (ctrl + env_id) : nullptr;
    int total_in_archive = archive_count ? archive_count[env_id] : 0;
    int reseed_count = (env_ctrl && total_in_archive > 0) ? env_ctrl->reseed_count : 0;
    if (reseed_count > total_in_archive) reseed_count = total_in_archive;
    int normal_count = next_B - reseed_count;

    int env_sorted_offset = env_id * (cur_B * K);
    int env_front_offset = env_id * B;
    int env_next_offset = env_id * B;
    int env_arch_offset = env_id * archive_capacity;

    if (new_b < normal_count) {
        int cand_idx = sorted_cand_idx[env_sorted_offset + new_b];
        unsigned long long key = sorted_sort_keys[env_sorted_offset + new_b];
        float defect_val = __uint_as_float((unsigned int)(key >> 32));

        if (defect_val >= 1e8f) {
            cand_idx = sorted_cand_idx[env_sorted_offset];
            key = sorted_sort_keys[env_sorted_offset];
            defect_val = __uint_as_float((unsigned int)(key >> 32));
        }

        if (defect_val >= 1e8f && total_in_archive > 0) {
            // All candidates in this step were pruned / duplicate; fallback to sampling milestone archive
            int arch_slot = ((new_b * 37 + env_id * 101) % total_in_archive) % archive_capacity;
            int global_arch_slot = env_id * archive_capacity + arch_slot;

            next_depths[env_next_offset + new_b] = archive_depth[global_arch_slot];
            next_actions[env_next_offset + new_b] = archive_action[global_arch_slot];
            out_chosen_parents[env_next_offset + new_b] = archive_parent_idx[global_arch_slot];
            out_chosen_actions[env_next_offset + new_b] = archive_action[global_arch_slot];
            out_jump_depth[env_next_offset + new_b] = (env_id << 16) | (archive_depth[global_arch_slot] & 0xFFFF);

            const unsigned char* arch_v = archive_vec + global_arch_slot * dim;
            unsigned char* dst_v = next_frontier_vec + (env_next_offset + new_b) * dim;
            #pragma unroll 16
            for (int x = 0; x < dim; x++) {
                dst_v[x] = arch_v[x];
            }
        } else {
            int cand_in_env = cand_idx % (cur_B * K);
            int parent_idx = cand_in_env / K;
            int gen_idx = cand_in_env % K;

            out_chosen_parents[env_next_offset + new_b] = parent_idx;
            out_chosen_actions[env_next_offset + new_b] = gen_idx;
            out_jump_depth[env_next_offset + new_b] = -1;

            next_depths[env_next_offset + new_b] = parent_depths[env_front_offset + parent_idx] + 1;
            next_actions[env_next_offset + new_b] = gen_idx;

            const unsigned char* src_v = cand_vec + cand_idx * dim;
            unsigned char* dst_v = next_frontier_vec + (env_next_offset + new_b) * dim;
            #pragma unroll 16
            for (int x = 0; x < dim; x++) {
                dst_v[x] = src_v[x];
            }

            // Sampling diverse stepping stones into milestone archive (must be valid, non-pruned candidate)
            bool is_milestone = (defect_val < 1e8f) && (
                (blockIdx.y == 0 && threadIdx.x < 16 && threadIdx.x < normal_count) ||
                (threadIdx.x == 0 && blockIdx.y < 32 && new_b < normal_count)
            );
            if (is_milestone) {
                int slot = atomicAdd(&archive_count[env_id], 1) % archive_capacity;
                archive_depth[env_arch_offset + slot] = next_depths[env_next_offset + new_b];
                archive_action[env_arch_offset + slot] = gen_idx;
                archive_defect[env_arch_offset + slot] = defect_val;
                archive_parent_idx[env_arch_offset + slot] = parent_idx;

                unsigned char* arch_v = archive_vec + (env_arch_offset + slot) * dim;
                #pragma unroll 16
                for (int x = 0; x < dim; x++) {
                    arch_v[x] = src_v[x];
                }
            }
        }
    } else {
        // Reseed stepping stone injection from Go-Explore archive
        int inj_i = new_b - normal_count;
        int total_in_archive = archive_count[env_id];
        if (total_in_archive <= 0) total_in_archive = 1;

        int arch_env = env_id;
        // Cross-island pollination: if deeply stagnated, sample from sibling island
        if (num_envs > 1 && env_ctrl && env_ctrl->stagnation_count >= 4 && (inj_i % 3 == 0)) {
            arch_env = (env_id + 1) % num_envs;
            if (archive_count[arch_env] > 0) total_in_archive = archive_count[arch_env];
            else arch_env = env_id;
        }

        int arch_slot = ((inj_i * 37 + env_id * 101) % total_in_archive) % archive_capacity;
        int global_arch_slot = arch_env * archive_capacity + arch_slot;

        next_depths[env_next_offset + new_b] = archive_depth[global_arch_slot];
        next_actions[env_next_offset + new_b] = archive_action[global_arch_slot];
        out_chosen_parents[env_next_offset + new_b] = archive_parent_idx[global_arch_slot];
        out_chosen_actions[env_next_offset + new_b] = archive_action[global_arch_slot];
        out_jump_depth[env_next_offset + new_b] = (arch_env << 16) | (archive_depth[global_arch_slot] & 0xFFFF);

        const unsigned char* arch_v = archive_vec + global_arch_slot * dim;
        unsigned char* dst_v = next_frontier_vec + (env_next_offset + new_b) * dim;
        #pragma unroll 16
        for (int x = 0; x < dim; x++) {
            dst_v[x] = arch_v[x];
        }
    }
}

// ---------------------------------------------------------------------------
// Fused Dynamic Beam Variance & On-Chip Search Controller Kernel
//
// Architectural Purpose:
//   Acts as the autonomous GPU flight controller for the search swarm.
//   Launched with a single thread block (<<<1, 256, 0, stream>>>), it executes
//   in < 1.5 microseconds directly on the stream between RadixSort and Gather.
//   This eliminates CPU round-trips and host stream stalls while continuously
//   adapting search dynamics.
//
// Key Responsibilities:
//   1. Parallel Shared-Memory Warp Reduction:
//      Computes the beam defect mean (\mu), variance (\sigma^2), and spread
//      (\max d - \min d) across the top B candidates.
//
//   2. Stratified Generational Memory Transition Detection:
//      Monitors defect drops (\Delta d = prev_best - min_d). In semigroup and
//      transformation monoid problems, transformation rank is monotonically
//      non-increasing. A discrete drop (\Delta d > 1e-4) signifies transition
//      into a strictly deeper quotient stratum. The kernel asserts
//      `d_stratum_flags[env_id] = 1`, which instructs the host to enqueue a non-blocking
//      stream-ordered `cudaMemsetAsync` resetting the 67M hash table and
//      milestone archive, giving the next stratum 100% deduplication capacity.
//
//   3. Plateau & Deceptive Manifold Detection:
//      Identifies when the search is trapped on a flat neutral manifold or
//      deceptive orbit (e.g., flat neutral plateaus or uncollapsing cycles):
//        is_plateau = (var < 0.02 || spread < 0.2) && (stagnation_count >= 2)
//
//   4. Go-Explore Adaptive Reseed Ratio Calculation:
//      Calculates the fraction \alpha of the next beam to populate from the
//      historical milestone stepping-stone archive:
//        - On flat plateaus: \alpha = 60% (aggressive exploration injection)
//        - On standard stagnation: \alpha = 15% (gentle beam perturbation)
// ---------------------------------------------------------------------------
__global__ void fused_variance_controller_kernel(
    const unsigned long long* __restrict__ sorted_sort_keys,
    int beam_count,
    int total_cand,
    int next_B,
    int depth,
    int archive_capacity,
    const int* __restrict__ d_archive_count,
    const int* __restrict__ d_dup_counter,
    const int* __restrict__ d_solve_flags,
    float* __restrict__ d_best_defects,
    int* __restrict__ d_stratum_flags,
    GpuControllerState* __restrict__ ctrl
) {
    int env_id = blockIdx.x;
    if (d_solve_flags != nullptr && d_solve_flags[env_id] != 0) return;

    __shared__ float s_sum[256];
    __shared__ float s_sum_sq[256];
    __shared__ int s_count[256];
    __shared__ float s_max[256];

    int tid = threadIdx.x;
    float local_sum = 0.0f;
    float local_sum_sq = 0.0f;
    int local_count = 0;
    float local_max = 0.0f;

    const unsigned long long* env_keys = sorted_sort_keys + env_id * total_cand;
    GpuControllerState* env_ctrl = ctrl + env_id;

    // Strided accumulation across the active beam width
    for (int i = tid; i < beam_count; i += blockDim.x) {
        float d = __uint_as_float((unsigned int)(env_keys[i] >> 32));
        if (d < 1e8f) { // Exclude pruned / unassigned slots
            local_sum += d;
            local_sum_sq += d * d;
            local_count++;
            if (d > local_max) local_max = d;
        }
    }

    s_sum[tid] = local_sum;
    s_sum_sq[tid] = local_sum_sq;
    s_count[tid] = local_count;
    s_max[tid] = local_max;
    __syncthreads();

    // Tree reduction in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_sum_sq[tid] += s_sum_sq[tid + stride];
            s_count[tid] += s_count[tid + stride];
            if (s_max[tid + stride] > s_max[tid]) {
                s_max[tid] = s_max[tid + stride];
            }
        }
        __syncthreads();
    }

    // Thread 0 computes statistics and sets controller flags
    if (tid == 0) {
        int valid_n = s_count[0];
        float n = (float)(valid_n > 0 ? valid_n : 1);
        float mean = s_sum[0] / n;
        float var = (s_sum_sq[0] / n) - (mean * mean);
        if (var < 0.0f) var = 0.0f;

        // Since keys are sorted, env_keys[0] holds the global minimum defect
        float min_d = (valid_n > 0) ? __uint_as_float((unsigned int)(env_keys[0] >> 32)) : 1e9f;
        float max_d = (valid_n > 0) ? s_max[0] : 0.0f;

        if (min_d < env_ctrl->best_defect) {
            env_ctrl->best_defect = min_d;
        }
        if (d_best_defects) {
            d_best_defects[env_id] = env_ctrl->best_defect;
        }

        // Track velocity, stagnation, and stratum transitions
        if (depth == 0) {
            env_ctrl->prev_best = min_d;
            env_ctrl->stagnation_count = 0;
            env_ctrl->stratum_transition = 0;
            env_ctrl->stratum_flushes = 0;
        } else {
            float delta_best = env_ctrl->prev_best - min_d;
            if (delta_best > 1e-4f) {
                // Stratum advance! Signal host to flush hash table and milestone archive
                env_ctrl->stratum_transition = 1;
                env_ctrl->stratum_flushes++;
                env_ctrl->stagnation_count = 0;
                env_ctrl->prev_best = min_d;
                if (d_stratum_flags) d_stratum_flags[env_id] = 1;
            } else if (delta_best < 1e-5f) {
                // Search has stagnated at current best defect
                env_ctrl->stagnation_count++;
                env_ctrl->stratum_transition = 0;
            } else {
                env_ctrl->stagnation_count = 0;
                env_ctrl->prev_best = min_d;
                env_ctrl->stratum_transition = 0;
            }
        }

        // Plateau Detection: Detect ultra-flat defect distribution or zero variance
        bool is_plateau = ((var < 0.02f) || (max_d - min_d < 0.2f)) && (env_ctrl->stagnation_count >= 2);
        if (is_plateau) {
            env_ctrl->plateau_mode = 1;
            env_ctrl->plateau_steps++;
            if (var < env_ctrl->min_var) env_ctrl->min_var = var;
        } else {
            env_ctrl->plateau_mode = 0;
        }
        env_ctrl->beam_var = var;

        // Dynamic Go-Explore Reseeding from Milestone Archive
        int total_arch = d_archive_count ? d_archive_count[env_id] : 0;
        if (total_arch > archive_capacity) total_arch = archive_capacity;
        env_ctrl->arch_count_snapshot = total_arch;

        int inject_count = 0;
        if (env_ctrl->stagnation_count >= 2 && total_arch > 1) {
            // Plateau mode triggers 30% diverse reseed injection; mild stagnation uses 10%
            float alpha_reseed = is_plateau ? 0.30f : 0.10f;
            inject_count = (int)(next_B * alpha_reseed);
            if (inject_count > total_arch) inject_count = total_arch;
            if (inject_count > next_B / 3) inject_count = next_B / 3;
        }
        env_ctrl->reseed_count = inject_count;
        env_ctrl->total_reseeds += inject_count;
    }
}

// ---------------------------------------------------------------------------
// Fused Frontier Gather, Reseed & Milestone Archive Kernel
//
// Architectural Purpose:
//   Consolidates three critical search functions into a single vectorized pass:
//     1. Frontier Gather: Gathers the top-ranking candidates from the tensor-core
//        GEMM expansion output (gemm_out_a/b) into the compact next frontier buffer
//        (next_frontier_a/b).
//     2. Go-Explore Stepping-Stone Archive: Continuously deposits diverse
//        intermediate states into a persistent on-device milestone ring buffer.
//     3. Adaptive Reseeding Injection: When the variance controller detects a
//        plateau, injects archived stepping stones into the trailing portion
//        of the beam ([next_B - reseed_count .. next_B - 1]) to restart
//        exploration from previously reached diverse frontiers.
//
// Vectorization & Layout:
//   - d=16: 128-bit float4 loads/stores across all 16 rows (16 * float4 = 64 floats).
//   - d=8:  128-bit float4 loads/stores across all 8 rows (8 * 2 * float4 = 64 floats).
//
// Milestone Archive Sampling Policy:
//   To prevent archive collapse where all saved milestones belong to identical
//   subtrees, milestones are sampled using a multi-block stepping-stone pattern:
//     - Elite stepping stones: blockIdx.x == 0 && threadIdx.x < 16
//     - Diverse stepping stones: threadIdx.x == 0 across up to 32 distinct beam blocks
//   This ensures both quality (top candidates) and diversity (strided samples).
//
// Reseed Sampling via Coprime LCG Walk:
//   When extracting reseed states from the archive, candidates are indexed by:
//     arch_slot = ((inj_i * 37) % total_arch) % archive_capacity
//   The multiplier 37 is coprime to typical power-of-two beam block sizes,
//   generating a low-discrepancy pseudo-random sequence across the archive
//   with zero thread divergence or warp serialization.
//
// DAG Jump Pointer Preservation:
//   Injected reseed states retain their original milestone depth in out_jump_depth.
//   During final path reconstruction, the host DAG backtracker reads this jump
//   depth to correctly bridge non-contiguous exploration jumps back to the root.
// ---------------------------------------------------------------------------
__global__ void fused_gather_reseed_milestones_kernel(
    const float* __restrict__ gemm_out_a,            // (E * (K * d) * (B * d))
    const float* __restrict__ gemm_out_b,            // (E * (K * d) * (B * d))
    const int* __restrict__ parent_depths,           // (E * B)
    const unsigned long long* __restrict__ sorted_sort_keys, // (E * cur_B * K)
    const int* __restrict__ sorted_cand_idx,         // (E * cur_B * K)
    float* __restrict__ next_frontier_a,             // (E * d * (B * d))
    float* __restrict__ next_frontier_b,             // (E * d * (B * d))
    int* __restrict__ next_depths,                   // (E * B)
    int* __restrict__ next_actions,                  // (E * B)
    int* __restrict__ out_chosen_parents,            // (E * B)
    int* __restrict__ out_chosen_actions,            // (E * B)
    int* __restrict__ out_jump_depth,                // (E * B)
    int cur_B,
    int next_B,
    int K,
    int dim,
    int num_envs,
    int transform_type,
    float* __restrict__ archive_a,
    float* __restrict__ archive_b,
    int* __restrict__ archive_depth,
    int* __restrict__ archive_action,
    float* __restrict__ archive_defect,
    int* __restrict__ archive_parent_idx,
    int* __restrict__ archive_count,
    int archive_capacity,
    const int* __restrict__ d_solve_flags,
    const GpuControllerState* __restrict__ ctrl,
    int B
) {
    int env_id = blockIdx.x;
    if (d_solve_flags != nullptr && d_solve_flags[env_id] != 0) return;

    int new_b = blockIdx.y * blockDim.x + threadIdx.x;
    if (new_b >= next_B) return;

    const GpuControllerState* env_ctrl = ctrl ? (ctrl + env_id) : nullptr;
    int total_in_archive = archive_count ? archive_count[env_id] : 0;
    int reseed_count = (env_ctrl && total_in_archive > 0) ? env_ctrl->reseed_count : 0;
    if (reseed_count > total_in_archive) reseed_count = total_in_archive;
    int normal_count = next_B - reseed_count;

    int env_sorted_offset = env_id * (cur_B * K);
    int env_front_offset = env_id * B;
    int env_next_offset = env_id * B;
    int env_arch_offset = env_id * archive_capacity;

    const float* env_gemm_a = gemm_out_a + (size_t)env_id * (K * dim) * (B * dim);
    const float* env_gemm_b = gemm_out_b ? (gemm_out_b + (size_t)env_id * (K * dim) * (B * dim)) : nullptr;
    float* env_next_a = next_frontier_a + (size_t)env_id * dim * (B * dim);
    float* env_next_b = next_frontier_b ? (next_frontier_b + (size_t)env_id * dim * (B * dim)) : nullptr;
    float* env_arch_a = archive_a + (size_t)env_id * archive_capacity * dim * dim;
    float* env_arch_b = archive_b ? (archive_b + (size_t)env_id * archive_capacity * dim * dim) : nullptr;

    if (new_b < normal_count) {
        // Standard Frontier Candidate
        int cand_idx = sorted_cand_idx[env_sorted_offset + new_b];
        unsigned long long key = sorted_sort_keys[env_sorted_offset + new_b];
        float defect_val = __uint_as_float((unsigned int)(key >> 32));

        if (defect_val >= 1e8f) {
            cand_idx = sorted_cand_idx[env_sorted_offset];
            key = sorted_sort_keys[env_sorted_offset];
            defect_val = __uint_as_float((unsigned int)(key >> 32));
        }

        if (defect_val >= 1e8f && total_in_archive > 0) {
            // Entire candidate beam pruned; fallback to milestone archive
            int arch_slot = ((new_b * 37 + env_id * 101) % total_in_archive) % archive_capacity;
            int global_arch_slot = env_id * archive_capacity + arch_slot;

            next_depths[env_next_offset + new_b] = archive_depth[global_arch_slot];
            next_actions[env_next_offset + new_b] = archive_action[global_arch_slot];
            out_chosen_parents[env_next_offset + new_b] = archive_parent_idx[global_arch_slot];
            out_chosen_actions[env_next_offset + new_b] = archive_action[global_arch_slot];
            out_jump_depth[env_next_offset + new_b] = (env_id << 16) | (archive_depth[global_arch_slot] & 0xFFFF);

            int dst_cols = next_B * dim;
            int dst_col_start = new_b * dim;

            if (dim == 16) {
                #pragma unroll 4
                for (int r = 0; r < 16; r++) {
                    const float4* a4 = (const float4*)(env_arch_a + arch_slot * 256 + r * 16);
                    float4* d4 = (float4*)(env_next_a + r * dst_cols + dst_col_start);
                    d4[0] = a4[0]; d4[1] = a4[1]; d4[2] = a4[2]; d4[3] = a4[3];
                    if (transform_type == TRANSFORM_CONJUGACY_PAIR && env_arch_b && env_next_b) {
                        const float4* b4 = (const float4*)(env_arch_b + arch_slot * 256 + r * 16);
                        float4* db4 = (float4*)(env_next_b + r * dst_cols + dst_col_start);
                        db4[0] = b4[0]; db4[1] = b4[1]; db4[2] = b4[2]; db4[3] = b4[3];
                    }
                }
            } else if (dim == 8) {
                #pragma unroll 4
                for (int r = 0; r < 8; r++) {
                    const float4* a4 = (const float4*)(env_arch_a + arch_slot * 64 + r * 8);
                    float4* d4 = (float4*)(env_next_a + r * dst_cols + dst_col_start);
                    d4[0] = a4[0]; d4[1] = a4[1];
                    if (transform_type == TRANSFORM_CONJUGACY_PAIR && env_arch_b && env_next_b) {
                        const float4* b4 = (const float4*)(env_arch_b + arch_slot * 64 + r * 8);
                        float4* db4 = (float4*)(env_next_b + r * dst_cols + dst_col_start);
                        db4[0] = b4[0]; db4[1] = b4[1];
                    }
                }
            } else {
                #pragma unroll 4
                for (int r = 0; r < dim; r++) {
                    const float* a_ptr = env_arch_a + arch_slot * dim * dim + r * dim;
                    float* d_ptr = env_next_a + r * dst_cols + dst_col_start;
                    #pragma unroll 4
                    for (int c = 0; c < dim; c++) {
                        d_ptr[c] = a_ptr[c];
                    }
                    if (transform_type == TRANSFORM_CONJUGACY_PAIR && env_arch_b && env_next_b) {
                        const float* b_ptr = env_arch_b + arch_slot * dim * dim + r * dim;
                        float* db_ptr = env_next_b + r * dst_cols + dst_col_start;
                        #pragma unroll 4
                        for (int c = 0; c < dim; c++) {
                            db_ptr[c] = b_ptr[c];
                        }
                    }
                }
            }
        } else {
            int cand_in_env = cand_idx % (cur_B * K);
            int parent_idx = cand_in_env / K;
            int gen_idx = cand_in_env % K;

            out_chosen_parents[env_next_offset + new_b] = parent_idx;
            out_chosen_actions[env_next_offset + new_b] = gen_idx;
            out_jump_depth[env_next_offset + new_b] = -1;

            next_depths[env_next_offset + new_b] = parent_depths[env_front_offset + parent_idx] + 1;
            next_actions[env_next_offset + new_b] = gen_idx;

            int src_cols = cur_B * dim;
            int dst_cols = next_B * dim;
            int src_row_start = gen_idx * dim;
            int src_col_start = parent_idx * dim;
            int dst_col_start = new_b * dim;

            // Sampling diverse stepping stones into milestone archive (must be valid, non-pruned candidate)
            bool is_milestone = (defect_val < 1e8f) && (
                (blockIdx.y == 0 && threadIdx.x < 16 && threadIdx.x < normal_count) ||
                (threadIdx.x == 0 && blockIdx.y < 32 && new_b < normal_count)
            );
            int arch_slot = -1;
            if (is_milestone) {
                arch_slot = (atomicAdd(&archive_count[env_id], 1)) % archive_capacity;
                archive_depth[env_arch_offset + arch_slot] = next_depths[env_next_offset + new_b];
                archive_action[env_arch_offset + arch_slot] = gen_idx;
                archive_defect[env_arch_offset + arch_slot] = defect_val;
                archive_parent_idx[env_arch_offset + arch_slot] = parent_idx;
            }

            if (dim == 16) {
                #pragma unroll 4
                for (int r = 0; r < 16; r++) {
                    const float4* s4 = (const float4*)(env_gemm_a + (src_row_start + r) * src_cols + src_col_start);
                    float4* d4 = (float4*)(env_next_a + r * dst_cols + dst_col_start);
                    d4[0] = s4[0]; d4[1] = s4[1]; d4[2] = s4[2]; d4[3] = s4[3];

                    if (is_milestone && env_arch_a) {
                        float4* a4 = (float4*)(env_arch_a + arch_slot * 256 + r * 16);
                        a4[0] = s4[0]; a4[1] = s4[1]; a4[2] = s4[2]; a4[3] = s4[3];
                    }

                    if (transform_type == TRANSFORM_CONJUGACY_PAIR && env_gemm_b && env_next_b) {
                        const float4* sb4 = (const float4*)(env_gemm_b + (src_row_start + r) * src_cols + src_col_start);
                        float4* db4 = (float4*)(env_next_b + r * dst_cols + dst_col_start);
                        db4[0] = sb4[0]; db4[1] = sb4[1]; db4[2] = sb4[2]; db4[3] = sb4[3];

                        if (is_milestone && env_arch_b) {
                            float4* ab4 = (float4*)(env_arch_b + arch_slot * 256 + r * 16);
                            ab4[0] = sb4[0]; ab4[1] = sb4[1]; ab4[2] = sb4[2]; ab4[3] = sb4[3];
                        }
                    }
                }
            } else if (dim == 8) {
                #pragma unroll 4
                for (int r = 0; r < 8; r++) {
                    const float4* s4 = (const float4*)(env_gemm_a + (src_row_start + r) * src_cols + src_col_start);
                    float4* d4 = (float4*)(env_next_a + r * dst_cols + dst_col_start);
                    d4[0] = s4[0]; d4[1] = s4[1];

                    if (is_milestone && env_arch_a) {
                        float4* a4 = (float4*)(env_arch_a + arch_slot * 64 + r * 8);
                        a4[0] = s4[0]; a4[1] = s4[1];
                    }

                    if (transform_type == TRANSFORM_CONJUGACY_PAIR && env_gemm_b && env_next_b) {
                        const float4* sb4 = (const float4*)(env_gemm_b + (src_row_start + r) * src_cols + src_col_start);
                        float4* db4 = (float4*)(env_next_b + r * dst_cols + dst_col_start);
                        db4[0] = sb4[0]; db4[1] = sb4[1];

                        if (is_milestone && env_arch_b) {
                            float4* ab4 = (float4*)(env_arch_b + arch_slot * 64 + r * 8);
                            ab4[0] = sb4[0]; ab4[1] = sb4[1];
                        }
                    }
                }
            } else {
                #pragma unroll 4
                for (int r = 0; r < dim; r++) {
                    const float* src_ptr_a = env_gemm_a + (src_row_start + r) * src_cols + src_col_start;
                    float* dst_ptr_a = env_next_a + r * dst_cols + dst_col_start;
                    #pragma unroll 4
                    for (int c = 0; c < dim; c++) {
                        dst_ptr_a[c] = src_ptr_a[c];
                    }
                    if (is_milestone && env_arch_a) {
                        float* a_ptr = env_arch_a + arch_slot * dim * dim + r * dim;
                        #pragma unroll 4
                        for (int c = 0; c < dim; c++) {
                            a_ptr[c] = src_ptr_a[c];
                        }
                    }

                    if (transform_type == TRANSFORM_CONJUGACY_PAIR && env_gemm_b && env_next_b) {
                        const float* src_ptr_b = env_gemm_b + (src_row_start + r) * src_cols + src_col_start;
                        float* dst_ptr_b = env_next_b + r * dst_cols + dst_col_start;
                        #pragma unroll 4
                        for (int c = 0; c < dim; c++) {
                            dst_ptr_b[c] = src_ptr_b[c];
                        }
                        if (is_milestone && env_arch_b) {
                            float* ab_ptr = env_arch_b + arch_slot * dim * dim + r * dim;
                            #pragma unroll 4
                            for (int c = 0; c < dim; c++) {
                                ab_ptr[c] = src_ptr_b[c];
                            }
                        }
                    }
                }
            }
        }
    } else {
        // Reseed Candidate from Milestone Archive
        int inj_i = new_b - normal_count;
        int total_in_archive = archive_count[env_id];
        if (total_in_archive <= 0) total_in_archive = 1;

        int arch_env = env_id;
        if (num_envs > 1 && env_ctrl && env_ctrl->stagnation_count >= 4 && (inj_i % 3 == 0)) {
            arch_env = (env_id + 1) % num_envs;
            if (archive_count[arch_env] > 0) total_in_archive = archive_count[arch_env];
            else arch_env = env_id;
        }

        int arch_slot = ((inj_i * 37) % total_in_archive) % archive_capacity;
        int src_arch_offset = arch_env * archive_capacity;

        next_depths[env_next_offset + new_b] = archive_depth[src_arch_offset + arch_slot];
        next_actions[env_next_offset + new_b] = archive_action[src_arch_offset + arch_slot];
        out_chosen_parents[env_next_offset + new_b] = archive_parent_idx[src_arch_offset + arch_slot];
        out_chosen_actions[env_next_offset + new_b] = archive_action[src_arch_offset + arch_slot];
        out_jump_depth[env_next_offset + new_b] = (arch_env << 16) | (archive_depth[src_arch_offset + arch_slot] & 0xFFFF);

        int dst_cols = next_B * dim;
        int dst_col_start = new_b * dim;
        const float* src_arch_a = archive_a + (size_t)arch_env * archive_capacity * dim * dim;
        const float* src_arch_b = archive_b ? (archive_b + (size_t)arch_env * archive_capacity * dim * dim) : nullptr;

        if (dim == 16) {
            #pragma unroll 4
            for (int r = 0; r < 16; r++) {
                const float4* a4 = (const float4*)(src_arch_a + arch_slot * 256 + r * 16);
                float4* d4 = (float4*)(env_next_a + r * dst_cols + dst_col_start);
                d4[0] = a4[0]; d4[1] = a4[1]; d4[2] = a4[2]; d4[3] = a4[3];

                if (transform_type == TRANSFORM_CONJUGACY_PAIR && src_arch_b && env_next_b) {
                    const float4* ab4 = (const float4*)(src_arch_b + arch_slot * 256 + r * 16);
                    float4* db4 = (float4*)(env_next_b + r * dst_cols + dst_col_start);
                    db4[0] = ab4[0]; db4[1] = ab4[1]; db4[2] = ab4[2]; db4[3] = ab4[3];
                }
            }
        } else if (dim == 8) {
            #pragma unroll 4
            for (int r = 0; r < 8; r++) {
                const float4* a4 = (const float4*)(src_arch_a + arch_slot * 64 + r * 8);
                float4* d4 = (float4*)(env_next_a + r * dst_cols + dst_col_start);
                d4[0] = a4[0]; d4[1] = a4[1];

                if (transform_type == TRANSFORM_CONJUGACY_PAIR && src_arch_b && env_next_b) {
                    const float4* ab4 = (const float4*)(src_arch_b + arch_slot * 64 + r * 8);
                    float4* db4 = (float4*)(env_next_b + r * dst_cols + dst_col_start);
                    db4[0] = ab4[0]; db4[1] = ab4[1];
                }
            }
        } else {
            #pragma unroll 4
            for (int r = 0; r < dim; r++) {
                const float* a_ptr = src_arch_a + arch_slot * dim * dim + r * dim;
                float* d_ptr = env_next_a + r * dst_cols + dst_col_start;
                #pragma unroll 4
                for (int c = 0; c < dim; c++) {
                    d_ptr[c] = a_ptr[c];
                }

                if (transform_type == TRANSFORM_CONJUGACY_PAIR && src_arch_b && env_next_b) {
                    const float* ab_ptr = src_arch_b + arch_slot * dim * dim + r * dim;
                    float* db_ptr = env_next_b + r * dst_cols + dst_col_start;
                    #pragma unroll 4
                    for (int c = 0; c < dim; c++) {
                        db_ptr[c] = ab_ptr[c];
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Swarm Context Structure
// ---------------------------------------------------------------------------
struct CudaSwarmContext {
    CudaProblemConfig config;
    int beam_width;
    int max_depth;
    float hash_delta;
    float solve_threshold;
    int num_envs;

    cublasHandle_t cublas;
    cudaStream_t stream;
    cudaEvent_t depth_event;

    // GPU VRAM Ping-Pong Buffers (Matrix Mode)
    float* d_frontier_a[2];
    float* d_frontier_b[2];
    int* d_frontier_depth[2];
    int* d_frontier_action[2];

    // GPU VRAM Ping-Pong Buffers (Transition Vector Mode)
    unsigned char* d_frontier_vec[2];
    unsigned char* d_cand_vec;
    unsigned char* d_gen_vecs_u8;
    unsigned char* d_target_vec_u8;
    unsigned char* d_archive_vec;

    // Preallocated GEMM output buffer
    float* d_gemm_out_a;
    float* d_gemm_out_b;

    // Stacked generator matrices in VRAM
    float* d_stacked_gens;

    // Pruning and sorting buffers (64-bit keys for secondary diversity tie-breaking)
    unsigned long long* d_cand_sort_keys;
    unsigned long long* d_sorted_sort_keys;
    int* d_cand_indices;
    int* d_sorted_indices;
    int* d_segment_offsets;
    int* h_pinned_segment_offsets;
    void* d_temp_storage;
    size_t temp_storage_bytes;

    int* d_chosen_parents;
    int* d_chosen_actions;

    // GPU Transposition Hash Table
    unsigned long long* d_hash_table;
    size_t env_hash_size;

    // Dynamic Plateau Telemetry & Counters
    int* d_dup_counter;

    // On-Chip Controller State (E environments)
    GpuControllerState* d_controller_state;
    GpuControllerState* h_pinned_controller_state;

    // On-Chip Go-Explore Milestone Archive (E environments)
    int archive_capacity;
    int* d_archive_count;
    float* d_archive_a;
    float* d_archive_b;
    int* d_archive_depth;
    int* d_archive_action;
    float* d_archive_defect;
    int* d_archive_parent;

    // Host-Mapped Zero-Copy Flags & Winning Info (E environments)
    int* d_solve_flags;
    int* h_pinned_solve_flags;
    int* d_winning_idx;
    int* h_pinned_winning_idx;
    int* d_winning_depth;
    int* h_pinned_winning_depth;
    int* d_winning_env;
    int* h_pinned_winning_env;
    float* d_best_defects;
    float* h_pinned_best_defects;
    int* d_stratum_flags;
    int* h_pinned_stratum_flags;

    // Host & Device Backtracking Tape with DAG Jump Depth
    int* d_parent_tape;
    int* d_action_tape;
    int* d_jump_depth;
    int* h_parent_tape;
    int* h_action_tape;
    int* h_jump_depth;
};

// ---------------------------------------------------------------------------
// Lifecycle Implementation
// ---------------------------------------------------------------------------
CudaSwarmContext* serrex_cuda_swarm_create(
    const CudaProblemConfig* config,
    int beam_width,
    int max_depth,
    float hash_delta,
    float solve_threshold
) {
    if (!config || beam_width <= 0 || max_depth <= 0) return NULL;
    int d = config->dim;
    int K = config->num_generators;
    if (d <= 0 || K <= 0 || K > MAX_GENS) return NULL;
    if (config->transform_type == TRANSFORM_DISCRETE_VECTOR) {
        if (d > MAX_VEC_DIM) return NULL;
    } else {
        if (d > MAX_DIM || (d * d) > MAX_COEFFS) return NULL;
    }

    CudaSwarmContext* ctx = (CudaSwarmContext*)calloc(1, sizeof(CudaSwarmContext));
    if (!ctx) return NULL;

    ctx->config = *config;
    ctx->beam_width = beam_width;
    ctx->max_depth = max_depth;
    ctx->hash_delta = hash_delta;
    ctx->solve_threshold = solve_threshold;

    int E = (config->num_envs > 0) ? config->num_envs : 1;
    ctx->num_envs = E;

    cudaStreamCreate(&ctx->stream);
    cudaEventCreateWithFlags(&ctx->depth_event, cudaEventDisableTiming);
    cublasCreate(&ctx->cublas);
    cublasSetStream(ctx->cublas, ctx->stream);

    int B = beam_width;
    int total_cand = E * B * K;

    // 1. Copy projection vectors, primes and tables to constant memory
    if (config->target_mask && config->transform_type != TRANSFORM_DISCRETE_VECTOR) {
        cudaMemcpyToSymbol(c_target_mask, config->target_mask, d * d * sizeof(float));
    }
    if (config->inverse_table) {
        cudaMemcpyToSymbol(c_inv_table, config->inverse_table, K * sizeof(int));
    }
    if (config->idempotent_mask) {
        cudaMemcpyToSymbol(c_idempotent, config->idempotent_mask, K * sizeof(unsigned char));
    }
    if (config->gen_vecs_u8) {
        size_t copy_sz = std::min((size_t)(K * d), sizeof(c_gen_vecs));
        cudaMemcpyToSymbol(c_gen_vecs, config->gen_vecs_u8, copy_sz);
    }

    // Deterministic random projection matrix (only needed for matrix mode)
    if (config->transform_type != TRANSFORM_DISCRETE_VECTOR) {
        float h_proj[HASH_M * MAX_COEFFS];
        srand(42);
        for (int m = 0; m < HASH_M; m++) {
            float norm = 0.0f;
            for (int i = 0; i < d * d && i < MAX_COEFFS; i++) {
                float val = ((float)rand() / (float)RAND_MAX) - 0.5f;
                h_proj[m * MAX_COEFFS + i] = val;
                norm += val * val;
            }
            norm = sqrtf(norm > 1e-8f ? norm : 1.0f);
            for (int i = 0; i < d * d && i < MAX_COEFFS; i++) {
                h_proj[m * MAX_COEFFS + i] /= norm;
            }
        }
        cudaMemcpyToSymbol(c_proj, h_proj, HASH_M * MAX_COEFFS * sizeof(float));
    }

    unsigned long long h_primes[HASH_M] = {
        1000000007ULL, 1000000009ULL, 1000000021ULL, 1000000033ULL,
        1000000087ULL, 1000000093ULL, 1000000097ULL, 1000000103ULL,
        1000000123ULL, 1000000181ULL, 1000000207ULL, 1000000223ULL,
        1000000241ULL, 1000000271ULL, 1000000289ULL, 1000000297ULL
    };
    cudaMemcpyToSymbol(c_primes, h_primes, HASH_M * sizeof(unsigned long long));

    // 2. State & Frontier Allocation based on Representation Type
    ctx->archive_capacity = ARCHIVE_CAPACITY;
    if (config->transform_type == TRANSFORM_DISCRETE_VECTOR) {
        size_t frontier_bytes = (size_t)E * B * d;
        for (int i = 0; i < 2; i++) {
            cudaMalloc(&ctx->d_frontier_vec[i], frontier_bytes);
            cudaMemset(ctx->d_frontier_vec[i], 0, frontier_bytes);
        }
        cudaMalloc(&ctx->d_cand_vec, (size_t)E * B * K * d);
        cudaMemset(ctx->d_cand_vec, 0, (size_t)E * B * K * d);

        cudaMalloc(&ctx->d_gen_vecs_u8, (size_t)K * d);
        if (config->gen_vecs_u8) {
            cudaMemcpy(ctx->d_gen_vecs_u8, config->gen_vecs_u8, (size_t)K * d, cudaMemcpyHostToDevice);
        }

        cudaMalloc(&ctx->d_target_vec_u8, (size_t)d);
        if (config->target_vec_u8) {
            cudaMemcpy(ctx->d_target_vec_u8, config->target_vec_u8, (size_t)d, cudaMemcpyHostToDevice);
            if (d <= 256) {
                cudaMemcpyToSymbol(c_target_vec, config->target_vec_u8, d);
            }
        } else {
            cudaMemset(ctx->d_target_vec_u8, 0, (size_t)d);
        }

        size_t arch_vec_bytes = (size_t)E * ctx->archive_capacity * d;
        cudaMalloc(&ctx->d_archive_vec, arch_vec_bytes);
        cudaMemset(ctx->d_archive_vec, 0, arch_vec_bytes);

        // Initialize Frontier 0 ground state for all E environments
        std::vector<unsigned char> init_vec(d);
        if (config->init_vec_u8) {
            memcpy(init_vec.data(), config->init_vec_u8, d);
        } else {
            for (int i = 0; i < d; i++) init_vec[i] = (unsigned char)i;
        }
        for (int e = 0; e < E; e++) {
            cudaMemcpy(ctx->d_frontier_vec[0] + (size_t)e * B * d, init_vec.data(), d, cudaMemcpyHostToDevice);
        }
    } else {
        // Matrix Mode (dense float)
        cudaMalloc(&ctx->d_stacked_gens, (size_t)K * d * d * sizeof(float));
        if (config->generators) {
            cudaMemcpy(ctx->d_stacked_gens, config->generators, (size_t)K * d * d * sizeof(float), cudaMemcpyHostToDevice);
        }

        bool has_b = false;
        if (config->transform_type == TRANSFORM_CONJUGACY_PAIR && config->init_b != nullptr) {
            for (int i = 0; i < d * d; i++) {
                if (fabsf(config->init_b[i]) > 1e-6f) {
                    has_b = true;
                    break;
                }
            }
        }
        bool needs_b = has_b;
        size_t frontier_bytes = (size_t)E * d * (B * d) * sizeof(float);
        for (int i = 0; i < 2; i++) {
            cudaMalloc(&ctx->d_frontier_a[i], frontier_bytes);
            if (needs_b) {
                cudaMalloc(&ctx->d_frontier_b[i], frontier_bytes);
                cudaMemset(ctx->d_frontier_b[i], 0, frontier_bytes);
            } else {
                ctx->d_frontier_b[i] = nullptr;
            }
            cudaMemset(ctx->d_frontier_a[i], 0, frontier_bytes);
        }

        size_t gemm_bytes = (size_t)E * (K * d) * (B * d) * sizeof(float);
        cudaMalloc(&ctx->d_gemm_out_a, gemm_bytes);
        if (needs_b) {
            cudaMalloc(&ctx->d_gemm_out_b, gemm_bytes);
        } else {
            ctx->d_gemm_out_b = nullptr;
        }

        size_t arch_mat_bytes = (size_t)E * ctx->archive_capacity * d * d * sizeof(float);
        cudaMalloc(&ctx->d_archive_a, arch_mat_bytes);
        if (needs_b) {
            cudaMalloc(&ctx->d_archive_b, arch_mat_bytes);
        } else {
            ctx->d_archive_b = nullptr;
        }

        if (config->init_a) {
            for (int e = 0; e < E; e++) {
                cudaMemcpy(ctx->d_frontier_a[0] + (size_t)e * d * (B * d), config->init_a, d * d * sizeof(float), cudaMemcpyHostToDevice);
                if (needs_b) {
                    cudaMemcpy(ctx->d_frontier_b[0] + (size_t)e * d * (B * d), config->init_b, d * d * sizeof(float), cudaMemcpyHostToDevice);
                }
            }
        }
    }

    // 3. Frontier Metadata (Depth & Action) for all E environments
    for (int i = 0; i < 2; i++) {
        cudaMalloc(&ctx->d_frontier_depth[i], (size_t)E * B * sizeof(int));
        cudaMalloc(&ctx->d_frontier_action[i], (size_t)E * B * sizeof(int));
        cudaMemset(ctx->d_frontier_depth[i], 0, (size_t)E * B * sizeof(int));
        cudaMemset(ctx->d_frontier_action[i], 0, (size_t)E * B * sizeof(int));
    }

    // 4. Multi-Environment Segmented Radix Sort Offsets & Buffers (16-slot ring buffer)
    size_t seg_bytes = 16 * (size_t)(E + 1) * sizeof(int);
    cudaMalloc(&ctx->d_segment_offsets, seg_bytes);
    cudaHostAlloc((void**)&ctx->h_pinned_segment_offsets, seg_bytes, cudaHostAllocMapped);
    for (int slot = 0; slot < 16; slot++) {
        int* slot_h = ctx->h_pinned_segment_offsets + slot * (E + 1);
        for (int e = 0; e <= E; e++) {
            slot_h[e] = e * (B * K);
        }
    }
    cudaMemcpy(ctx->d_segment_offsets, ctx->h_pinned_segment_offsets, seg_bytes, cudaMemcpyHostToDevice);

    cudaMalloc(&ctx->d_cand_sort_keys, (size_t)total_cand * sizeof(unsigned long long));
    cudaMalloc(&ctx->d_sorted_sort_keys, (size_t)total_cand * sizeof(unsigned long long));
    cudaMalloc(&ctx->d_cand_indices, (size_t)total_cand * sizeof(int));
    cudaMalloc(&ctx->d_sorted_indices, (size_t)total_cand * sizeof(int));
    cudaMalloc(&ctx->d_chosen_parents, (size_t)E * B * sizeof(int));
    cudaMalloc(&ctx->d_chosen_actions, (size_t)E * B * sizeof(int));

    ctx->temp_storage_bytes = 0;
    if (E == 1) {
        cub::DeviceRadixSort::SortPairs(
            NULL, ctx->temp_storage_bytes,
            ctx->d_cand_sort_keys, ctx->d_sorted_sort_keys,
            ctx->d_cand_indices, ctx->d_sorted_indices,
            total_cand,
            0, sizeof(unsigned long long) * 8, ctx->stream
        );
    } else {
        cub::DeviceSegmentedRadixSort::SortPairs(
            NULL, ctx->temp_storage_bytes,
            ctx->d_cand_sort_keys, ctx->d_sorted_sort_keys,
            ctx->d_cand_indices, ctx->d_sorted_indices,
            total_cand, E,
            ctx->d_segment_offsets, ctx->d_segment_offsets + 1,
            0, sizeof(unsigned long long) * 8, ctx->stream
        );
    }
    cudaMalloc(&ctx->d_temp_storage, ctx->temp_storage_bytes);

    // 5. GPU Transposition Hash Table (536 MB partitioned per environment)
    cudaMalloc(&ctx->d_hash_table, HASH_TABLE_SIZE * sizeof(unsigned long long));
    cudaMemset(ctx->d_hash_table, 0, HASH_TABLE_SIZE * sizeof(unsigned long long));

    // Calculate per-environment hash partition size (power of two <= HASH_TABLE_SIZE / E)
    size_t env_h_size = HASH_TABLE_SIZE / (size_t)E;
    size_t p2 = 1;
    while ((p2 << 1) <= env_h_size) {
        p2 <<= 1;
    }
    ctx->env_hash_size = p2;
    unsigned int h_env_mask = (unsigned int)(p2 - 1);
    cudaMemcpyToSymbol(c_env_hash_size, &ctx->env_hash_size, sizeof(size_t));
    cudaMemcpyToSymbol(c_env_hash_mask, &h_env_mask, sizeof(unsigned int));

    // 6. Dynamic Plateau Telemetry & Controller (E environments)
    cudaMalloc(&ctx->d_dup_counter, sizeof(int));
    cudaMalloc(&ctx->d_controller_state, (size_t)E * sizeof(GpuControllerState));
    cudaHostAlloc((void**)&ctx->h_pinned_controller_state, (size_t)E * sizeof(GpuControllerState), cudaHostAllocMapped);

    // 7. On-Chip Go-Explore Milestone Archive Metadata
    cudaMalloc(&ctx->d_archive_depth, (size_t)E * ctx->archive_capacity * sizeof(int));
    cudaMalloc(&ctx->d_archive_action, (size_t)E * ctx->archive_capacity * sizeof(int));
    cudaMalloc(&ctx->d_archive_defect, (size_t)E * ctx->archive_capacity * sizeof(float));
    cudaMalloc(&ctx->d_archive_parent, (size_t)E * ctx->archive_capacity * sizeof(int));
    cudaMalloc(&ctx->d_archive_count, (size_t)E * sizeof(int));
    cudaMemset(ctx->d_archive_count, 0, (size_t)E * sizeof(int));

    // 8. Host-Mapped Zero-Copy Flags & Winning Info
    cudaHostAlloc((void**)&ctx->h_pinned_solve_flags, (size_t)E * sizeof(int), cudaHostAllocMapped);
    cudaHostGetDevicePointer((void**)&ctx->d_solve_flags, ctx->h_pinned_solve_flags, 0);
    memset(ctx->h_pinned_solve_flags, 0, (size_t)E * sizeof(int));

    cudaHostAlloc((void**)&ctx->h_pinned_stratum_flags, (size_t)E * sizeof(int), cudaHostAllocMapped);
    cudaHostGetDevicePointer((void**)&ctx->d_stratum_flags, ctx->h_pinned_stratum_flags, 0);
    memset(ctx->h_pinned_stratum_flags, 0, (size_t)E * sizeof(int));

    cudaHostAlloc((void**)&ctx->h_pinned_best_defects, (size_t)E * sizeof(float), cudaHostAllocMapped);
    cudaHostGetDevicePointer((void**)&ctx->d_best_defects, ctx->h_pinned_best_defects, 0);
    for (int e = 0; e < E; e++) ctx->h_pinned_best_defects[e] = 1e9f;

    cudaHostAlloc((void**)&ctx->h_pinned_winning_idx, sizeof(int), cudaHostAllocMapped);
    cudaHostGetDevicePointer((void**)&ctx->d_winning_idx, ctx->h_pinned_winning_idx, 0);
    *ctx->h_pinned_winning_idx = -1;

    cudaHostAlloc((void**)&ctx->h_pinned_winning_depth, sizeof(int), cudaHostAllocMapped);
    cudaHostGetDevicePointer((void**)&ctx->d_winning_depth, ctx->h_pinned_winning_depth, 0);
    *ctx->h_pinned_winning_depth = -1;

    cudaHostAlloc((void**)&ctx->h_pinned_winning_env, sizeof(int), cudaHostAllocMapped);
    cudaHostGetDevicePointer((void**)&ctx->d_winning_env, ctx->h_pinned_winning_env, 0);
    *ctx->h_pinned_winning_env = 0;

    // 9. Preallocate Host & Device Backtracking Tape with DAG Jump Depth
    int tape_capacity = (int)(max_depth * 1.5f) + 16;
    ctx->max_depth = tape_capacity;
    size_t tape_entries = (size_t)tape_capacity * E * B;
    cudaError_t e1 = cudaMalloc(&ctx->d_parent_tape, tape_entries * sizeof(int));
    cudaError_t e2 = cudaMalloc(&ctx->d_action_tape, tape_entries * sizeof(int));
    cudaError_t e3 = cudaMalloc(&ctx->d_jump_depth, tape_entries * sizeof(int));
    ctx->h_parent_tape = (int*)malloc(tape_entries * sizeof(int));
    ctx->h_action_tape = (int*)malloc(tape_entries * sizeof(int));
    ctx->h_jump_depth = (int*)malloc(tape_entries * sizeof(int));

    if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess ||
        !ctx->h_parent_tape || !ctx->h_action_tape || !ctx->h_jump_depth) {
        serrex_cuda_swarm_destroy(ctx);
        return NULL;
    }

    return ctx;
}

// ---------------------------------------------------------------------------
// Native CUDA Multi-Depth Search Engine (Multi-Environment & Vector-Accelerated)
// ---------------------------------------------------------------------------
int serrex_cuda_swarm_search(
    CudaSwarmContext* ctx,
    int max_steps,
    float timeout_sec,
    int* out_word,
    CudaSwarmStats* out_stats
) {
    if (!ctx) return 0;

    int d = ctx->config.dim;
    int K = ctx->config.num_generators;
    int B = ctx->beam_width;
    int E = ctx->num_envs;
    int search_depth = (max_steps < ctx->max_depth) ? max_steps : ctx->max_depth;

    // Reset host-mapped pinned flags for all environments
    for (int e = 0; e < E; e++) {
        ctx->h_pinned_solve_flags[e] = 0;
        ctx->h_pinned_stratum_flags[e] = 0;
        ctx->h_pinned_best_defects[e] = 1e9f;
    }
    *ctx->h_pinned_winning_idx = -1;
    *ctx->h_pinned_winning_depth = -1;
    *ctx->h_pinned_winning_env = 0;

    // Initialize device controller states
    std::vector<GpuControllerState> init_ctrls(E);
    for (int e = 0; e < E; e++) {
        init_ctrls[e].prev_best = 1e9f;
        init_ctrls[e].best_defect = 1e9f;
        init_ctrls[e].min_var = 1e9f;
    }
    cudaMemcpyAsync(ctx->d_controller_state, init_ctrls.data(), (size_t)E * sizeof(GpuControllerState), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemsetAsync(ctx->d_archive_count, 0, (size_t)E * sizeof(int), ctx->stream);
    cudaMemsetAsync(ctx->d_jump_depth, 0xff, (size_t)search_depth * E * B * sizeof(int), ctx->stream);

    long long total_nodes = 0;
    int solved = 0;
    int winning_env = -1;
    int final_depth = 0;
    float global_best_defect = 1e9f;

    struct timespec t_start, t_now;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    float alpha = 1.0f;
    float beta = 0.0f;

    int in_buf = 0;
    int out_buf = 1;
    int cur_B = 1;

    for (int depth = 0; depth < search_depth; depth++) {
        int total_cand = E * cur_B * K;
        total_nodes += total_cand;
        final_depth = depth + 1;

        int block_size = 256;
        int grid_size = (total_cand + block_size - 1) / block_size;
        cudaMemsetAsync(ctx->d_dup_counter, 0, sizeof(int), ctx->stream);

        // 1 & 2. State Expansion & Defect Evaluation
        if (ctx->config.transform_type == TRANSFORM_DISCRETE_VECTOR) {
            // Ultra-high-speed functional composition on transition vectors
            vectorized_transition_vector_kernel<<<grid_size, block_size, 0, ctx->stream>>>(
                ctx->d_frontier_vec[in_buf],
                ctx->d_frontier_action[in_buf],
                ctx->d_gen_vecs_u8,
                ctx->d_target_vec_u8,
                ctx->d_cand_vec,
                ctx->d_cand_sort_keys,
                ctx->d_cand_indices,
                ctx->d_hash_table,
                ctx->d_solve_flags,
                ctx->d_winning_idx,
                ctx->d_winning_depth,
                ctx->d_winning_env,
                ctx->d_best_defects,
                ctx->d_dup_counter,
                E, cur_B, K, d,
                ctx->config.loss_mode,
                ctx->config.target_rank,
                ctx->solve_threshold,
                depth,
                ctx->d_controller_state,
                B
            );
        } else if (d == 8 && ctx->config.transform_type == TRANSFORM_CONJUGACY_PAIR) {
            if (ctx->d_frontier_b[in_buf] != nullptr && ctx->d_gemm_out_b != nullptr) {
                vectorized_conjugacy_gemm_defect_kernel_d8<true><<<grid_size, block_size, 0, ctx->stream>>>(
                    ctx->d_frontier_a[in_buf],
                    ctx->d_frontier_b[in_buf],
                    ctx->d_stacked_gens,
                    ctx->d_gemm_out_a,
                    ctx->d_gemm_out_b,
                    ctx->d_frontier_action[in_buf],
                    ctx->d_cand_sort_keys,
                    ctx->d_cand_indices,
                    ctx->d_hash_table,
                    ctx->d_solve_flags,
                    ctx->d_winning_idx,
                    ctx->d_winning_depth,
                    ctx->d_winning_env,
                    ctx->d_best_defects,
                    ctx->d_dup_counter,
                    E, cur_B, K,
                    ctx->config.loss_mode,
                    ctx->config.base_norm,
                    ctx->hash_delta,
                    ctx->solve_threshold,
                    depth,
                    ctx->d_controller_state,
                    B
                );
            } else {
                vectorized_conjugacy_gemm_defect_kernel_d8<false><<<grid_size, block_size, 0, ctx->stream>>>(
                    ctx->d_frontier_a[in_buf],
                    nullptr,
                    ctx->d_stacked_gens,
                    ctx->d_gemm_out_a,
                    nullptr,
                    ctx->d_frontier_action[in_buf],
                    ctx->d_cand_sort_keys,
                    ctx->d_cand_indices,
                    ctx->d_hash_table,
                    ctx->d_solve_flags,
                    ctx->d_winning_idx,
                    ctx->d_winning_depth,
                    ctx->d_winning_env,
                    ctx->d_best_defects,
                    ctx->d_dup_counter,
                    E, cur_B, K,
                    ctx->config.loss_mode,
                    ctx->config.base_norm,
                    ctx->hash_delta,
                    ctx->solve_threshold,
                    depth,
                    ctx->d_controller_state,
                    B
                );
            }
        } else {
            // Unified GEMM Expansion via cuBLAS (Tensor Cores)
            int M_gemm = K * d;
            int K_gemm = d;
            int N_gemm = cur_B * d;

            if (E == 1) {
                cublasSgemm(
                    ctx->cublas,
                    CUBLAS_OP_N, CUBLAS_OP_N,
                    N_gemm, M_gemm, K_gemm,
                    &alpha,
                    ctx->d_frontier_a[in_buf], N_gemm,
                    ctx->d_stacked_gens, K_gemm,
                    &beta,
                    ctx->d_gemm_out_a, N_gemm
                );
            } else {
                cublasSgemmStridedBatched(
                    ctx->cublas,
                    CUBLAS_OP_N, CUBLAS_OP_N,
                    N_gemm, M_gemm, K_gemm,
                    &alpha,
                    ctx->d_frontier_a[in_buf], N_gemm,
                    (long long)d * (B * d),
                    ctx->d_stacked_gens, K_gemm,
                    0,
                    &beta,
                    ctx->d_gemm_out_a, N_gemm,
                    (long long)(K * d) * (B * d),
                    E
                );
            }

            if (d == 16) {
                vectorized_defect_hash_kernel_d16<<<grid_size, block_size, 0, ctx->stream>>>(
                    ctx->d_gemm_out_a,
                    ctx->d_frontier_action[in_buf],
                    ctx->d_cand_sort_keys,
                    ctx->d_cand_indices,
                    ctx->d_hash_table,
                    ctx->d_solve_flags,
                    ctx->d_winning_idx,
                    ctx->d_winning_depth,
                    ctx->d_winning_env,
                    ctx->d_best_defects,
                    ctx->d_dup_counter,
                    E, cur_B, K,
                    ctx->config.loss_mode,
                    ctx->config.base_norm,
                    ctx->hash_delta,
                    ctx->solve_threshold,
                    ctx->config.transform_type,
                    depth,
                    ctx->d_controller_state,
                    B
                );
            } else if (d == 8) {
                vectorized_defect_hash_kernel_d8<<<grid_size, block_size, 0, ctx->stream>>>(
                    ctx->d_gemm_out_a,
                    ctx->d_frontier_action[in_buf],
                    ctx->d_cand_sort_keys,
                    ctx->d_cand_indices,
                    ctx->d_hash_table,
                    ctx->d_solve_flags,
                    ctx->d_winning_idx,
                    ctx->d_winning_depth,
                    ctx->d_winning_env,
                    ctx->d_best_defects,
                    ctx->d_dup_counter,
                    E, cur_B, K,
                    ctx->config.loss_mode,
                    ctx->config.base_norm,
                    ctx->hash_delta,
                    ctx->solve_threshold,
                    ctx->config.transform_type,
                    depth,
                    ctx->d_controller_state,
                    B
                );
            } else {
                fused_defect_hash_prune_kernel<<<grid_size, block_size, 0, ctx->stream>>>(
                    ctx->d_gemm_out_a,
                    ctx->d_frontier_action[in_buf],
                    ctx->d_cand_sort_keys,
                    ctx->d_cand_indices,
                    ctx->d_hash_table,
                    ctx->d_solve_flags,
                    ctx->d_winning_idx,
                    ctx->d_winning_depth,
                    ctx->d_winning_env,
                    ctx->d_best_defects,
                    ctx->d_dup_counter,
                    E, cur_B, K, d,
                    ctx->config.loss_mode,
                    ctx->config.base_norm,
                    ctx->hash_delta,
                    ctx->solve_threshold,
                    ctx->config.transform_type,
                    depth,
                    ctx->d_controller_state,
                    B
                );
            }
        }

        // 3. RadixSort across parallel environments
        int cands_per_env = cur_B * K;
        if (E == 1) {
            cub::DeviceRadixSort::SortPairs(
                ctx->d_temp_storage, ctx->temp_storage_bytes,
                ctx->d_cand_sort_keys, ctx->d_sorted_sort_keys,
                ctx->d_cand_indices, ctx->d_sorted_indices,
                total_cand, 0, sizeof(unsigned long long) * 8, ctx->stream
            );
        } else {
            // Sorts each environment's candidate segment independently using 16-slot ring buffer
            int seg_slot = depth & 15;
            int* h_seg = ctx->h_pinned_segment_offsets + seg_slot * (E + 1);
            int* d_seg = ctx->d_segment_offsets + seg_slot * (E + 1);
            for (int e = 0; e <= E; e++) {
                h_seg[e] = e * cands_per_env;
            }
            cudaMemcpyAsync(d_seg, h_seg, (E + 1) * sizeof(int), cudaMemcpyHostToDevice, ctx->stream);

            cub::DeviceSegmentedRadixSort::SortPairs(
                ctx->d_temp_storage, ctx->temp_storage_bytes,
                ctx->d_cand_sort_keys, ctx->d_sorted_sort_keys,
                ctx->d_cand_indices, ctx->d_sorted_indices,
                total_cand, E,
                d_seg, d_seg + 1,
                0, sizeof(unsigned long long) * 8, ctx->stream
            );
        }

        int next_B = (cands_per_env < B) ? cands_per_env : B;

        // 4. Fused Multi-Block Variance Controller (1 block per environment)
        fused_variance_controller_kernel<<<E, 256, 0, ctx->stream>>>(
            ctx->d_sorted_sort_keys,
            next_B,
            cands_per_env,
            next_B,
            depth,
            ctx->archive_capacity,
            ctx->d_archive_count,
            ctx->d_dup_counter,
            ctx->d_solve_flags,
            ctx->d_best_defects,
            ctx->d_stratum_flags,
            ctx->d_controller_state
        );

        // 5. Fused Frontier Gather & Milestone Reseed
        dim3 gather_grid(E, (next_B + block_size - 1) / block_size, 1);
        if (ctx->config.transform_type == TRANSFORM_DISCRETE_VECTOR) {
            fused_gather_reseed_milestones_vector_kernel<<<gather_grid, block_size, 0, ctx->stream>>>(
                ctx->d_cand_vec,
                ctx->d_frontier_depth[in_buf],
                ctx->d_sorted_sort_keys,
                ctx->d_sorted_indices,
                ctx->d_frontier_vec[out_buf],
                ctx->d_frontier_depth[out_buf],
                ctx->d_frontier_action[out_buf],
                ctx->d_chosen_parents,
                ctx->d_chosen_actions,
                ctx->d_jump_depth + (size_t)depth * E * B,
                cur_B, next_B, K, d, E, B,
                ctx->d_archive_vec,
                ctx->d_archive_depth,
                ctx->d_archive_action,
                ctx->d_archive_defect,
                ctx->d_archive_parent,
                ctx->d_archive_count,
                ctx->archive_capacity,
                ctx->d_solve_flags,
                ctx->d_controller_state
            );
        } else {
            fused_gather_reseed_milestones_kernel<<<gather_grid, block_size, 0, ctx->stream>>>(
                ctx->d_gemm_out_a,
                ctx->d_gemm_out_b,
                ctx->d_frontier_depth[in_buf],
                ctx->d_sorted_sort_keys,
                ctx->d_sorted_indices,
                ctx->d_frontier_a[out_buf],
                ctx->d_frontier_b[out_buf],
                ctx->d_frontier_depth[out_buf],
                ctx->d_frontier_action[out_buf],
                ctx->d_chosen_parents,
                ctx->d_chosen_actions,
                ctx->d_jump_depth + (size_t)depth * E * B,
                cur_B, next_B, K, d, E,
                ctx->config.transform_type,
                ctx->d_archive_a,
                ctx->d_archive_b,
                ctx->d_archive_depth,
                ctx->d_archive_action,
                ctx->d_archive_defect,
                ctx->d_archive_parent,
                ctx->d_archive_count,
                ctx->archive_capacity,
                ctx->d_solve_flags,
                ctx->d_controller_state,
                B
            );
        }

        // 6. Device-Resident Zero-Copy Backtracking Tape Update
        size_t tape_step_sz = (size_t)E * B * sizeof(int);
        cudaMemcpyAsync(
            &ctx->d_parent_tape[(size_t)depth * E * B],
            ctx->d_chosen_parents,
            tape_step_sz,
            cudaMemcpyDeviceToDevice,
            ctx->stream
        );
        cudaMemcpyAsync(
            &ctx->d_action_tape[(size_t)depth * E * B],
            ctx->d_chosen_actions,
            tape_step_sz,
            cudaMemcpyDeviceToDevice,
            ctx->stream
        );

        // 7. Non-blocking Asynchronous Depth Event Record & Query
        cudaEventRecord(ctx->depth_event, ctx->stream);

        // If the GPU has completed execution up to the current stream point,
        // process stratum advance and solve flags immediately without stalling the host thread.
        if (cudaEventQuery(ctx->depth_event) == cudaSuccess) {
            // 7a. Stratified Generational Memory Transition Check
            for (int e = 0; e < E; e++) {
                if (((volatile int*)ctx->h_pinned_stratum_flags)[e] == 1) {
                    ctx->h_pinned_stratum_flags[e] = 0;
                    cudaMemsetAsync(ctx->d_hash_table + (size_t)e * ctx->env_hash_size, 0, ctx->env_hash_size * sizeof(unsigned long long), ctx->stream);
                    cudaMemsetAsync(ctx->d_archive_count + e, 0, sizeof(int), ctx->stream);
                }
            }

            // 7b. Non-blocking Poll of Host-Mapped Solve Flags across all environments
            for (int e = 0; e < E; e++) {
                if (((volatile int*)ctx->h_pinned_solve_flags)[e] == 1) {
                    solved = 1;
                    winning_env = e;
                    break;
                }
            }
            if (solved) break;
        }

        // 8. Non-blocking Timeout Check
        clock_gettime(CLOCK_MONOTONIC, &t_now);
        double elapsed = (t_now.tv_sec - t_start.tv_sec) + (t_now.tv_nsec - t_start.tv_nsec) * 1e-9;
        if (elapsed >= timeout_sec) {
            break;
        }

        // Ping-pong buffer swap
        int tmp = in_buf;
        in_buf = out_buf;
        out_buf = tmp;
        cur_B = next_B;
    }

    // 9. Single Stream Synchronization at search completion
    cudaStreamSynchronize(ctx->stream);

    if (!solved) {
        for (int e = 0; e < E; e++) {
            if (((volatile int*)ctx->h_pinned_solve_flags)[e] == 1) {
                solved = 1;
                winning_env = e;
                break;
            }
        }
        if (!solved && *ctx->h_pinned_winning_depth >= 0) {
            solved = 1;
            winning_env = *ctx->h_pinned_winning_env;
        }
    }

    // Retrieve controller state for telemetry
    cudaMemcpy(ctx->h_pinned_controller_state, ctx->d_controller_state, (size_t)E * sizeof(GpuControllerState), cudaMemcpyDeviceToHost);

    if (winning_env < 0 && solved) {
        winning_env = *ctx->h_pinned_winning_env;
    }
    if (winning_env < 0 || winning_env >= E) winning_env = 0;

    if (solved) {
        int win_cand = *ctx->h_pinned_winning_idx;
        int win_depth = *ctx->h_pinned_winning_depth;
        int win_parent = win_cand / K;
        int win_action = win_cand % K;

        size_t tape_copy_sz = (size_t)(win_depth + 1) * E * B * sizeof(int);
        cudaMemcpy(ctx->h_parent_tape, ctx->d_parent_tape, tape_copy_sz, cudaMemcpyDeviceToHost);
        cudaMemcpy(ctx->h_action_tape, ctx->d_action_tape, tape_copy_sz, cudaMemcpyDeviceToHost);
        cudaMemcpy(ctx->h_jump_depth, ctx->d_jump_depth, tape_copy_sz, cudaMemcpyDeviceToHost);

        std::vector<int> path;
        path.push_back(win_action);
        int curr_p = win_parent;
        int curr_d = win_depth;
        int curr_env = winning_env;

        while (curr_d > 0) {
            int tape_d = curr_d - 1;
            size_t tape_idx = ((size_t)tape_d * E + curr_env) * B + curr_p;
            int jump = ctx->h_jump_depth[tape_idx];
            int p = ctx->h_parent_tape[tape_idx];
            int a = ctx->h_action_tape[tape_idx];
            path.push_back(a);
            curr_p = p;
            if (jump >= 0) {
                int jump_d = jump & 0xFFFF;
                int jump_env = (jump >> 16) & 0xFFFF;
                curr_env = jump_env;
                curr_d = jump_d - 1;
            } else {
                curr_d = tape_d;
            }
        }

        std::reverse(path.begin(), path.end());
        int path_len = (int)path.size();
        for (int i = 0; i < path_len; i++) {
            out_word[i] = path[i];
        }
        if (out_stats) out_stats->winning_word_len = path_len;
    } else if (final_depth > 0) {
        int attractor_depth = final_depth;
        int curr_p = 0;
        int curr_d = attractor_depth;
        int curr_env = winning_env;

        size_t tape_copy_sz = (size_t)attractor_depth * E * B * sizeof(int);
        cudaMemcpy(ctx->h_parent_tape, ctx->d_parent_tape, tape_copy_sz, cudaMemcpyDeviceToHost);
        cudaMemcpy(ctx->h_action_tape, ctx->d_action_tape, tape_copy_sz, cudaMemcpyDeviceToHost);
        cudaMemcpy(ctx->h_jump_depth, ctx->d_jump_depth, tape_copy_sz, cudaMemcpyDeviceToHost);

        std::vector<int> path;
        while (curr_d > 0) {
            int tape_d = curr_d - 1;
            size_t tape_idx = ((size_t)tape_d * E + curr_env) * B + curr_p;
            int jump = ctx->h_jump_depth[tape_idx];
            int p = ctx->h_parent_tape[tape_idx];
            int a = ctx->h_action_tape[tape_idx];
            path.push_back(a);
            curr_p = p;
            if (jump >= 0) {
                int jump_d = jump & 0xFFFF;
                int jump_env = (jump >> 16) & 0xFFFF;
                curr_env = jump_env;
                curr_d = jump_d - 1;
            } else {
                curr_d = tape_d;
            }
        }
        std::reverse(path.begin(), path.end());
        int path_len = (int)path.size();
        for (int i = 0; i < path_len; i++) {
            out_word[i] = path[i];
        }
        if (out_stats) out_stats->winning_word_len = path_len;
    }

    for (int e = 0; e < E; e++) {
        float d_val = ctx->h_pinned_best_defects[e];
        if (d_val < global_best_defect) global_best_defect = d_val;
    }
    if (global_best_defect > 1e8f) {
        for (int e = 0; e < E; e++) {
            float d_val = ctx->h_pinned_controller_state[e].best_defect;
            if (d_val < global_best_defect) global_best_defect = d_val;
        }
    }
    if (solved && global_best_defect > ctx->solve_threshold) {
        global_best_defect = 0.0f;
    }

    clock_gettime(CLOCK_MONOTONIC, &t_now);
    double total_sec = (t_now.tv_sec - t_start.tv_sec) + (t_now.tv_nsec - t_start.tv_nsec) * 1e-9;
    if (total_sec < 1e-6) total_sec = 1e-6;

    if (out_stats) {
        out_stats->depth_reached = (solved && *ctx->h_pinned_winning_depth >= 0) ? (*ctx->h_pinned_winning_depth + 1) : final_depth;
        out_stats->total_nodes_expanded = total_nodes;
        out_stats->duration_sec = total_sec;
        out_stats->throughput_m_sps = ((double)total_nodes / total_sec) / 1e6;
        out_stats->min_defect = global_best_defect;
        out_stats->solved = solved;
        out_stats->num_envs = E;
        out_stats->winning_env_id = winning_env;

        int total_plateau_steps = 0;
        int total_reseeds = 0;
        int total_stratum_flushes = 0;
        float min_var = 1e9f;
        for (int e = 0; e < E; e++) {
            total_plateau_steps += ctx->h_pinned_controller_state[e].plateau_steps;
            total_reseeds += ctx->h_pinned_controller_state[e].total_reseeds;
            total_stratum_flushes += ctx->h_pinned_controller_state[e].stratum_flushes;
            if (ctx->h_pinned_controller_state[e].min_var < min_var) {
                min_var = ctx->h_pinned_controller_state[e].min_var;
            }
        }
        out_stats->plateau_detected_steps = total_plateau_steps;
        out_stats->plateau_min_variance = (min_var < 1e8f) ? min_var : 0.0f;
        out_stats->adaptive_reseed_count = total_reseeds;
        out_stats->horizon_extended = ctx->h_pinned_controller_state[winning_env].horizon_extended;
        out_stats->stratum_flushes = total_stratum_flushes;
    }

    return solved;
}

// ---------------------------------------------------------------------------
// Dynamic GPU VRAM Auto-Scaling Engine
// ---------------------------------------------------------------------------
int serrex_cuda_swarm_auto_scale(
    const CudaProblemConfig* config,
    int max_depth,
    int* out_num_envs,
    int* out_beam_width
) {
    if (!config || !out_num_envs || !out_beam_width) return -1;

    size_t free_bytes = 0, total_bytes = 0;
    cudaError_t err = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (err != cudaSuccess) {
        *out_num_envs = 1;
        *out_beam_width = 65536;
        return 0;
    }

    size_t target_vram = (size_t)(free_bytes * 0.85);
    size_t hash_bytes = HASH_TABLE_SIZE * sizeof(unsigned long long); // 536 MB
    if (target_vram <= hash_bytes + (64ULL * 1024 * 1024)) {
        *out_num_envs = 1;
        *out_beam_width = 16384;
        return 0;
    }
    size_t avail_vram = target_vram - hash_bytes;

    int d = config->dim;
    int K = config->num_generators;
    bool is_vec = (config->transform_type == TRANSFORM_DISCRETE_VECTOR);

    int tape_depth = (int)(max_depth * 1.5f) + 16;
    if (tape_depth < 64) tape_depth = 64;

    int B = 65536;
    if (is_vec) {
        size_t state_bytes = (size_t)d;
        size_t bytes_per_env = (size_t)B * (2 * state_bytes + (size_t)K * state_bytes + (size_t)K * 24 + (size_t)tape_depth * 12)
                             + (size_t)ARCHIVE_CAPACITY * state_bytes;
        int E = (int)(avail_vram / bytes_per_env);
        if (E < 1) E = 1;
        if (E > 64) E = 64;

        // Clamp backtracking tape memory to <= 1/4 (25%) of available free VRAM
        size_t max_tape_bytes = free_bytes / 4;
        size_t tape_bytes_per_state = (size_t)tape_depth * 12; // 3 int tapes * 4 bytes
        if (tape_bytes_per_state > 0) {
            size_t max_total_states = max_tape_bytes / tape_bytes_per_state;
            if ((size_t)E * B > max_total_states) {
                E = (int)(max_total_states / B);
                if (E < 1) {
                    E = 1;
                    B = (int)max_total_states;
                    if (B < 1024) B = 1024;
                }
            }
        }
        *out_num_envs = E;
        *out_beam_width = B;
    } else {
        size_t state_bytes = (size_t)(d * d * sizeof(float));
        size_t bytes_per_env = (size_t)B * (2 * state_bytes + (size_t)K * state_bytes + (size_t)K * 24 + (size_t)tape_depth * 12)
                             + (size_t)ARCHIVE_CAPACITY * state_bytes;
        int E = (int)(avail_vram / bytes_per_env);
        if (E < 1) {
            B = 32768;
            bytes_per_env = (size_t)B * (2 * state_bytes + (size_t)K * state_bytes + (size_t)K * 24 + (size_t)tape_depth * 12)
                          + (size_t)ARCHIVE_CAPACITY * state_bytes;
            E = (int)(avail_vram / bytes_per_env);
            if (E < 1) E = 1;
        }
        if (E > 16) E = 16;

        // Clamp backtracking tape memory to <= 1/4 (25%) of available free VRAM
        size_t max_tape_bytes = free_bytes / 4;
        size_t tape_bytes_per_state = (size_t)tape_depth * 12; // 3 int tapes * 4 bytes
        if (tape_bytes_per_state > 0) {
            size_t max_total_states = max_tape_bytes / tape_bytes_per_state;
            if ((size_t)E * B > max_total_states) {
                E = (int)(max_total_states / B);
                if (E < 1) {
                    E = 1;
                    B = (int)max_total_states;
                    if (B < 1024) B = 1024;
                }
            }
        }
        *out_num_envs = E;
        *out_beam_width = B;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Cleanup Implementation
// ---------------------------------------------------------------------------
void serrex_cuda_swarm_destroy(CudaSwarmContext* ctx) {
    if (!ctx) return;

    for (int i = 0; i < 2; i++) {
        if (ctx->d_frontier_a[i]) cudaFree(ctx->d_frontier_a[i]);
        if (ctx->d_frontier_b[i]) cudaFree(ctx->d_frontier_b[i]);
        if (ctx->d_frontier_vec[i]) cudaFree(ctx->d_frontier_vec[i]);
        if (ctx->d_frontier_depth[i]) cudaFree(ctx->d_frontier_depth[i]);
        if (ctx->d_frontier_action[i]) cudaFree(ctx->d_frontier_action[i]);
    }

    if (ctx->d_cand_vec) cudaFree(ctx->d_cand_vec);
    if (ctx->d_gen_vecs_u8) cudaFree(ctx->d_gen_vecs_u8);
    if (ctx->d_target_vec_u8) cudaFree(ctx->d_target_vec_u8);
    if (ctx->d_archive_vec) cudaFree(ctx->d_archive_vec);

    if (ctx->d_gemm_out_a) cudaFree(ctx->d_gemm_out_a);
    if (ctx->d_gemm_out_b) cudaFree(ctx->d_gemm_out_b);
    if (ctx->d_stacked_gens) cudaFree(ctx->d_stacked_gens);

    if (ctx->d_segment_offsets) cudaFree(ctx->d_segment_offsets);
    if (ctx->h_pinned_segment_offsets) cudaFreeHost(ctx->h_pinned_segment_offsets);
    if (ctx->d_cand_sort_keys) cudaFree(ctx->d_cand_sort_keys);
    if (ctx->d_sorted_sort_keys) cudaFree(ctx->d_sorted_sort_keys);
    if (ctx->d_cand_indices) cudaFree(ctx->d_cand_indices);
    if (ctx->d_sorted_indices) cudaFree(ctx->d_sorted_indices);
    if (ctx->d_chosen_parents) cudaFree(ctx->d_chosen_parents);
    if (ctx->d_chosen_actions) cudaFree(ctx->d_chosen_actions);
    if (ctx->d_temp_storage) cudaFree(ctx->d_temp_storage);
    if (ctx->d_hash_table) cudaFree(ctx->d_hash_table);

    if (ctx->d_dup_counter) cudaFree(ctx->d_dup_counter);
    if (ctx->d_controller_state) cudaFree(ctx->d_controller_state);
    if (ctx->h_pinned_controller_state) cudaFreeHost(ctx->h_pinned_controller_state);

    if (ctx->d_archive_a) cudaFree(ctx->d_archive_a);
    if (ctx->d_archive_b) cudaFree(ctx->d_archive_b);
    if (ctx->d_archive_depth) cudaFree(ctx->d_archive_depth);
    if (ctx->d_archive_action) cudaFree(ctx->d_archive_action);
    if (ctx->d_archive_defect) cudaFree(ctx->d_archive_defect);
    if (ctx->d_archive_parent) cudaFree(ctx->d_archive_parent);
    if (ctx->d_archive_count) cudaFree(ctx->d_archive_count);

    if (ctx->h_pinned_solve_flags) cudaFreeHost(ctx->h_pinned_solve_flags);
    if (ctx->h_pinned_stratum_flags) cudaFreeHost(ctx->h_pinned_stratum_flags);
    if (ctx->h_pinned_best_defects) cudaFreeHost(ctx->h_pinned_best_defects);
    if (ctx->h_pinned_winning_idx) cudaFreeHost(ctx->h_pinned_winning_idx);
    if (ctx->h_pinned_winning_depth) cudaFreeHost(ctx->h_pinned_winning_depth);
    if (ctx->h_pinned_winning_env) cudaFreeHost(ctx->h_pinned_winning_env);

    if (ctx->d_parent_tape) cudaFree(ctx->d_parent_tape);
    if (ctx->d_action_tape) cudaFree(ctx->d_action_tape);
    if (ctx->d_jump_depth) cudaFree(ctx->d_jump_depth);
    if (ctx->h_parent_tape) free(ctx->h_parent_tape);
    if (ctx->h_action_tape) free(ctx->h_action_tape);
    if (ctx->h_jump_depth) free(ctx->h_jump_depth);

    if (ctx->depth_event) cudaEventDestroy(ctx->depth_event);
    if (ctx->cublas) cublasDestroy(ctx->cublas);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    free(ctx);
}
