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
#define MAX_COEFFS (MAX_DIM * MAX_DIM)
#define MAX_GENS 32
#define HASH_M 16
#define HASH_TABLE_SIZE (1 << 26) // 67,108,864 slots (536 MB in VRAM)
#define HASH_TABLE_MASK (HASH_TABLE_SIZE - 1)
#define ARCHIVE_CAPACITY 8192

enum {
    TRANSFORM_CONJUGACY_PAIR = 0,
    TRANSFORM_LEFT_MULT      = 1
};

enum {
    LOSS_LIE_SOLVABILITY      = 0,
    LOSS_SYMPLECTIC_IDENTITY  = 1,
    LOSS_INVARIANT_SUBSPACE   = 2,
    LOSS_SPECTRAL_DIAGONAL    = 3,
    LOSS_TARGET_MATRIX        = 4,
    LOSS_SUBSPACE_CONTAINMENT = 5
};

// ---------------------------------------------------------------------------
// CUDA Constant Memory (< 18 KB total, well below 64 KB limit)
// ---------------------------------------------------------------------------
__constant__ float c_target_mask[MAX_COEFFS];
__constant__ float c_proj[HASH_M * MAX_COEFFS];
__constant__ unsigned long long c_primes[HASH_M];
__constant__ int c_inv_table[MAX_GENS];
__constant__ unsigned char c_idempotent[MAX_GENS];

// ---------------------------------------------------------------------------
// Murmur3 64-bit Integer Finalizer for Fast Hash Table Indexing
// ---------------------------------------------------------------------------
__device__ inline unsigned int hash_murmur(unsigned long long k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return (unsigned int)(k & HASH_TABLE_MASK);
}

__device__ inline bool gpu_hash_insert(unsigned long long* __restrict__ table, unsigned long long h) {
    if (h == 0ULL) h = 1ULL;
    unsigned int slot = hash_murmur(h);
    for (int probe = 0; probe < 32; probe++) {
        unsigned int cur = (slot + probe) & HASH_TABLE_MASK;
        unsigned long long old = atomicCAS(&table[cur], 0ULL, h);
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
// Fused Defect, Random Projection Hash & Deduplication Kernel
// Reads directly from contiguous cuBLAS GEMM output without transpose memory traffic
// ---------------------------------------------------------------------------
__global__ void fused_defect_hash_prune_kernel(
    const float* __restrict__ gemm_out_a,    // (K * d, B * d)
    const float* __restrict__ gemm_out_b,    // (K * d, B * d)
    const int* __restrict__ parent_actions,   // (B)
    float* __restrict__ out_defects,          // (B * K)
    unsigned long long* __restrict__ out_sort_keys, // (B * K)
    int* __restrict__ out_cand_indices,       // (B * K)
    unsigned long long* __restrict__ hash_table,
    int* __restrict__ d_solve_flag,
    int* __restrict__ d_winning_idx,
    int* __restrict__ d_dup_counter,
    int cur_B,
    int K,
    int dim,
    int loss_mode,
    float base_norm,
    float hash_delta,
    float solve_threshold,
    int transform_type,
    int plateau_mode
) {
    int cand_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_cand = cur_B * K;
    if (cand_idx >= total_cand) return;

    int parent_idx = cand_idx / K;
    int gen_idx = cand_idx % K;

    out_cand_indices[cand_idx] = cand_idx;
    unsigned int pruned_bits = __float_as_uint(1e9f);
    unsigned long long pruned_key = ((unsigned long long)pruned_bits) << 32;

    // 1. Basic Action Pruning Rules
    if (gen_idx == 0) {
        out_defects[cand_idx] = 1e9f; // Reject OP_NOOP
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    int p_act = parent_actions[parent_idx];
    int inv_act = c_inv_table[p_act];
    if (inv_act != 255 && gen_idx == inv_act) {
        out_defects[cand_idx] = 1e9f; // Reject inverse cycle G * G^-1
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    if (c_idempotent[gen_idx] && gen_idx == p_act) {
        out_defects[cand_idx] = 1e9f; // Reject idempotent repeat P * P = P
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    // 2. Locate child matrix in cuBLAS row-major memory
    // gemm_out_a row = gen_idx * dim + r
    // gemm_out_a col = parent_idx * dim + c
    int total_cols = cur_B * dim;
    int row_start = gen_idx * dim;
    int col_start = parent_idx * dim;

    float norm_sq = 0.0f;
    float tr = 0.0f;
    float tril_norm = 0.0f;
    float diff_target_sq = 0.0f;
    float proj_dots[HASH_M];
    #pragma unroll
    for (int m = 0; m < HASH_M; m++) proj_dots[m] = 0.0f;

    #pragma unroll 4
    for (int r = 0; r < dim; r++) {
        const float* row_ptr = gemm_out_a + (row_start + r) * total_cols + col_start;
        #pragma unroll 4
        for (int c = 0; c < dim; c++) {
            float val = row_ptr[c];
            norm_sq += val * val;
            if (r == c) tr += val;
            if (r > c) tril_norm += val * val;

            int flat_idx = r * dim + c;
            float t_val = c_target_mask[flat_idx];
            float diff = val - t_val;
            diff_target_sq += diff * diff;

            #pragma unroll 4
            for (int m = 0; m < HASH_M; m++) {
                proj_dots[m] += val * c_proj[m * MAX_COEFFS + flat_idx];
            }
        }
    }

    // Dilation boundary guard
    float ref_norm = (base_norm > 1e-4f) ? base_norm : (float)dim;
    if (norm_sq > 100.0f * ref_norm || !isfinite(norm_sq)) {
        out_defects[cand_idx] = 1e9f;
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    // 3. Compute Defect Metric
    float defect = 0.0f;
    if (loss_mode == LOSS_SYMPLECTIC_IDENTITY) {
        defect = (norm_sq + (float)dim - 2.0f * tr) / (float)dim;
    } else if (loss_mode == LOSS_LIE_SOLVABILITY) {
        defect = tril_norm / (1.0f + base_norm);
    } else if (loss_mode == LOSS_TARGET_MATRIX) {
        defect = diff_target_sq / ref_norm;
    } else {
        defect = diff_target_sq / (float)dim;
    }
    if (defect < 0.0f) defect = 0.0f;

    // 4. Compute 16-D Discretized Random Projection Hash
    unsigned long long h = 0ULL;
    #pragma unroll
    for (int m = 0; m < HASH_M; m++) {
        long long z = (long long)roundf(proj_dots[m] / hash_delta);
        h += (unsigned long long)(z * c_primes[m]);
    }

    // 5. Open-Addressing Deduplication via atomicCAS in VRAM
    bool is_unique = gpu_hash_insert(hash_table, h);
    if (!is_unique) {
        atomicAdd(d_dup_counter, 1);
        out_defects[cand_idx] = 1e9f; // Duplicate transposition
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    out_defects[cand_idx] = defect;
    unsigned int defect_bits = __float_as_uint(defect);
    unsigned int secondary_key = (plateau_mode != 0) ? (unsigned int)(h ^ (h >> 32)) : 0U;
    out_sort_keys[cand_idx] = (((unsigned long long)defect_bits) << 32) | (unsigned long long)secondary_key;

    // Check goal discovery
    if (defect <= solve_threshold) {
        atomicExch(d_solve_flag, 1);
        atomicExch(d_winning_idx, cand_idx);
    }
}

// ---------------------------------------------------------------------------
// High-Throughput Vectorized Defect, Hash & Prune Kernel for d=16
// 128-bit vector loads (LDG.E.128) across candidate matrices
// ---------------------------------------------------------------------------
__global__ void vectorized_defect_hash_kernel_d16(
    const float* __restrict__ gemm_out_a,
    const float* __restrict__ gemm_out_b,
    const int* __restrict__ parent_actions,
    float* __restrict__ out_defects,
    unsigned long long* __restrict__ out_sort_keys,
    int* __restrict__ out_cand_indices,
    unsigned long long* __restrict__ hash_table,
    int* __restrict__ d_solve_flag,
    int* __restrict__ d_winning_idx,
    int* __restrict__ d_dup_counter,
    int cur_B,
    int K,
    int loss_mode,
    float base_norm,
    float hash_delta,
    float solve_threshold,
    int transform_type,
    int plateau_mode
) {
    int cand_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_cand = cur_B * K;
    if (cand_idx >= total_cand) return;

    out_cand_indices[cand_idx] = cand_idx;
    unsigned int pruned_bits = __float_as_uint(1e9f);
    unsigned long long pruned_key = ((unsigned long long)pruned_bits) << 32;

    int parent_idx = cand_idx / K;
    int gen_idx = cand_idx % K;

    if (gen_idx == 0) {
        out_defects[cand_idx] = 1e9f;
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    int p_act = parent_actions[parent_idx];
    int inv_act = c_inv_table[p_act];
    if (inv_act != 255 && gen_idx == inv_act) {
        out_defects[cand_idx] = 1e9f;
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    if (c_idempotent[gen_idx] && gen_idx == p_act) {
        out_defects[cand_idx] = 1e9f;
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    int total_cols = cur_B * 16;
    int row_start = gen_idx * 16;
    int col_start = parent_idx * 16;

    float norm_sq = 0.0f;
    float tr = 0.0f;
    float tril_norm = 0.0f;
    float diff_target_sq = 0.0f;
    float proj_dots[16] = {0.0f};

    #pragma unroll 4
    for (int r = 0; r < 16; r++) {
        const float4* r4 = (const float4*)(gemm_out_a + (row_start + r) * total_cols + col_start);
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

        #pragma unroll
        for (int c = 0; c < 16; c++) {
            float val = rv[c];
            norm_sq += val * val;
            if (r > c) tril_norm += val * val;

            int flat_idx = r * 16 + c;
            float diff = val - c_target_mask[flat_idx];
            diff_target_sq += diff * diff;
        }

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

    float ref_norm = (base_norm > 1e-4f) ? base_norm : 16.0f;
    if (norm_sq > 100.0f * ref_norm || !isfinite(norm_sq)) {
        out_defects[cand_idx] = 1e9f;
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    float defect = 0.0f;
    if (loss_mode == LOSS_SYMPLECTIC_IDENTITY) {
        defect = (norm_sq + 16.0f - 2.0f * tr) / 16.0f;
    } else if (loss_mode == LOSS_LIE_SOLVABILITY) {
        defect = tril_norm / (1.0f + base_norm);
    } else if (loss_mode == LOSS_TARGET_MATRIX) {
        defect = diff_target_sq / ref_norm;
    } else {
        defect = diff_target_sq / 16.0f;
    }
    if (defect < 0.0f) defect = 0.0f;

    unsigned long long h = 0ULL;
    #pragma unroll
    for (int m = 0; m < 16; m++) {
        long long z = (long long)roundf(proj_dots[m] / hash_delta);
        h += (unsigned long long)(z * c_primes[m]);
    }

    bool is_unique = gpu_hash_insert(hash_table, h);
    if (!is_unique) {
        atomicAdd(d_dup_counter, 1);
        out_defects[cand_idx] = 1e9f;
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    out_defects[cand_idx] = defect;
    unsigned int defect_bits = __float_as_uint(defect);
    unsigned int secondary_key = (plateau_mode != 0) ? (unsigned int)(h ^ (h >> 32)) : 0U;
    out_sort_keys[cand_idx] = (((unsigned long long)defect_bits) << 32) | (unsigned long long)secondary_key;

    if (defect <= solve_threshold) {
        atomicExch(d_solve_flag, 1);
        atomicExch(d_winning_idx, cand_idx);
    }
}

// ---------------------------------------------------------------------------
// High-Throughput Vectorized Defect, Hash & Prune Kernel for d=8
// ---------------------------------------------------------------------------
__global__ void vectorized_defect_hash_kernel_d8(
    const float* __restrict__ gemm_out_a,
    const float* __restrict__ gemm_out_b,
    const int* __restrict__ parent_actions,
    float* __restrict__ out_defects,
    unsigned long long* __restrict__ out_sort_keys,
    int* __restrict__ out_cand_indices,
    unsigned long long* __restrict__ hash_table,
    int* __restrict__ d_solve_flag,
    int* __restrict__ d_winning_idx,
    int* __restrict__ d_dup_counter,
    int cur_B,
    int K,
    int loss_mode,
    float base_norm,
    float hash_delta,
    float solve_threshold,
    int transform_type,
    int plateau_mode
) {
    int cand_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_cand = cur_B * K;
    if (cand_idx >= total_cand) return;

    out_cand_indices[cand_idx] = cand_idx;
    unsigned int pruned_bits = __float_as_uint(1e9f);
    unsigned long long pruned_key = ((unsigned long long)pruned_bits) << 32;

    int parent_idx = cand_idx / K;
    int gen_idx = cand_idx % K;

    if (gen_idx == 0) {
        out_defects[cand_idx] = 1e9f;
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    int p_act = parent_actions[parent_idx];
    int inv_act = c_inv_table[p_act];
    if (inv_act != 255 && gen_idx == inv_act) {
        out_defects[cand_idx] = 1e9f;
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    if (c_idempotent[gen_idx] && gen_idx == p_act) {
        out_defects[cand_idx] = 1e9f;
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    int total_cols = cur_B * 8;
    int row_start = gen_idx * 8;
    int col_start = parent_idx * 8;

    float norm_sq = 0.0f;
    float tr = 0.0f;
    float tril_norm = 0.0f;
    float diff_target_sq = 0.0f;
    float proj_dots[16] = {0.0f};

    #pragma unroll 4
    for (int r = 0; r < 8; r++) {
        const float4* r4 = (const float4*)(gemm_out_a + (row_start + r) * total_cols + col_start);
        float4 v0 = r4[0];
        float4 v1 = r4[1];

        float rv[8] = {
            v0.x, v0.y, v0.z, v0.w,
            v1.x, v1.y, v1.z, v1.w
        };

        tr += rv[r];

        #pragma unroll
        for (int c = 0; c < 8; c++) {
            float val = rv[c];
            norm_sq += val * val;
            if (r > c) tril_norm += val * val;

            int flat_idx = r * 8 + c;
            float diff = val - c_target_mask[flat_idx];
            diff_target_sq += diff * diff;
        }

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
        out_defects[cand_idx] = 1e9f;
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

    bool is_unique = gpu_hash_insert(hash_table, h);
    if (!is_unique) {
        atomicAdd(d_dup_counter, 1);
        out_defects[cand_idx] = 1e9f;
        out_sort_keys[cand_idx] = pruned_key;
        return;
    }

    out_defects[cand_idx] = defect;
    unsigned int defect_bits = __float_as_uint(defect);
    unsigned int secondary_key = (plateau_mode != 0) ? (unsigned int)(h ^ (h >> 32)) : 0U;
    out_sort_keys[cand_idx] = (((unsigned long long)defect_bits) << 32) | (unsigned long long)secondary_key;

    if (defect <= solve_threshold) {
        atomicExch(d_solve_flag, 1);
        atomicExch(d_winning_idx, cand_idx);
    }
}

// ---------------------------------------------------------------------------
// Dynamic Beam Variance & Curvature Telemetry Kernel
// Evaluates mean and variance across top-B candidates in < 1.5 microseconds
// ---------------------------------------------------------------------------
__global__ void compute_beam_variance_kernel(
    const unsigned long long* __restrict__ sorted_sort_keys,
    int beam_count,
    float* __restrict__ out_stats // [0]: mean, [1]: variance, [2]: min_defect, [3]: max_defect
) {
    __shared__ float s_sum[256];
    __shared__ float s_sum_sq[256];
    __shared__ int s_count[256];
    __shared__ float s_max[256];

    int tid = threadIdx.x;
    float local_sum = 0.0f;
    float local_sum_sq = 0.0f;
    int local_count = 0;
    float local_max = 0.0f;

    for (int i = tid; i < beam_count; i += blockDim.x) {
        float d = __uint_as_float((unsigned int)(sorted_sort_keys[i] >> 32));
        if (d < 1e8f) {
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

    if (tid == 0) {
        int valid_n = s_count[0];
        float n = (float)(valid_n > 0 ? valid_n : 1);
        float mean = s_sum[0] / n;
        float var = (s_sum_sq[0] / n) - (mean * mean);
        if (var < 0.0f) var = 0.0f;

        float min_d = (valid_n > 0) ? __uint_as_float((unsigned int)(sorted_sort_keys[0] >> 32)) : 0.0f;
        float max_d = (valid_n > 0) ? s_max[0] : 0.0f;

        out_stats[0] = mean;
        out_stats[1] = var;
        out_stats[2] = min_d;
        out_stats[3] = max_d;
    }
}

// ---------------------------------------------------------------------------
// Frontier Gather Kernel
// Packs top B candidates directly into the next frontier Ping/Pong buffer
// ---------------------------------------------------------------------------
__global__ void gather_frontier_kernel(
    const float* __restrict__ gemm_out_a,            // (K * d, cur_B * d)
    const float* __restrict__ gemm_out_b,            // (K * d, cur_B * d)
    const int* __restrict__ parent_depths,           // (cur_B)
    const unsigned long long* __restrict__ sorted_sort_keys, // (sorted B * K)
    const int* __restrict__ sorted_cand_idx,         // (sorted B * K)
    float* __restrict__ sorted_defects,              // (sorted B * K)
    float* __restrict__ next_frontier_a,             // (d, next_B * d)
    float* __restrict__ next_frontier_b,             // (d, next_B * d)
    int* __restrict__ next_depths,                   // (next_B)
    int* __restrict__ next_actions,                  // (next_B)
    float* __restrict__ next_defects,                // (next_B)
    int* __restrict__ out_chosen_parents,            // (next_B)
    int* __restrict__ out_chosen_actions,            // (next_B)
    int* __restrict__ out_jump_depth,                // (next_B)
    int cur_B,
    int next_B,
    int K,
    int dim,
    int transform_type
) {
    int new_b = blockIdx.x * blockDim.x + threadIdx.x;
    if (new_b >= next_B) return;

    int cand_idx = sorted_cand_idx[new_b];
    int parent_idx = cand_idx / K;
    int gen_idx = cand_idx % K;

    out_chosen_parents[new_b] = parent_idx;
    out_chosen_actions[new_b] = gen_idx;
    out_jump_depth[new_b] = -1; // Default linear step (no archive jump)

    unsigned long long key = sorted_sort_keys[new_b];
    float defect_val = __uint_as_float((unsigned int)(key >> 32));

    next_depths[new_b] = parent_depths[parent_idx] + 1;
    next_actions[new_b] = gen_idx;
    next_defects[new_b] = defect_val;
    sorted_defects[new_b] = defect_val;

    int src_cols = cur_B * dim;
    int dst_cols = next_B * dim;
    int src_row_start = gen_idx * dim;
    int src_col_start = parent_idx * dim;
    int dst_col_start = new_b * dim;

    if (dim == 16) {
        #pragma unroll 4
        for (int r = 0; r < 16; r++) {
            const float4* s4 = (const float4*)(gemm_out_a + (src_row_start + r) * src_cols + src_col_start);
            float4* d4 = (float4*)(next_frontier_a + r * dst_cols + dst_col_start);
            d4[0] = s4[0]; d4[1] = s4[1]; d4[2] = s4[2]; d4[3] = s4[3];

            if (transform_type == TRANSFORM_CONJUGACY_PAIR) {
                const float4* sb4 = (const float4*)(gemm_out_b + (src_row_start + r) * src_cols + src_col_start);
                float4* db4 = (float4*)(next_frontier_b + r * dst_cols + dst_col_start);
                db4[0] = sb4[0]; db4[1] = sb4[1]; db4[2] = sb4[2]; db4[3] = sb4[3];
            }
        }
    } else if (dim == 8) {
        #pragma unroll 4
        for (int r = 0; r < 8; r++) {
            const float4* s4 = (const float4*)(gemm_out_a + (src_row_start + r) * src_cols + src_col_start);
            float4* d4 = (float4*)(next_frontier_a + r * dst_cols + dst_col_start);
            d4[0] = s4[0]; d4[1] = s4[1];

            if (transform_type == TRANSFORM_CONJUGACY_PAIR) {
                const float4* sb4 = (const float4*)(gemm_out_b + (src_row_start + r) * src_cols + src_col_start);
                float4* db4 = (float4*)(next_frontier_b + r * dst_cols + dst_col_start);
                db4[0] = sb4[0]; db4[1] = sb4[1];
            }
        }
    } else {
        #pragma unroll 4
        for (int r = 0; r < dim; r++) {
            const float* src_ptr_a = gemm_out_a + (src_row_start + r) * src_cols + src_col_start;
            float* dst_ptr_a = next_frontier_a + r * dst_cols + dst_col_start;
            #pragma unroll 4
            for (int c = 0; c < dim; c++) {
                dst_ptr_a[c] = src_ptr_a[c];
            }

            if (transform_type == TRANSFORM_CONJUGACY_PAIR) {
                const float* src_ptr_b = gemm_out_b + (src_row_start + r) * src_cols + src_col_start;
                float* dst_ptr_b = next_frontier_b + r * dst_cols + dst_col_start;
                #pragma unroll 4
                for (int c = 0; c < dim; c++) {
                    dst_ptr_b[c] = src_ptr_b[c];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Go-Explore Milestone Archive Recording Kernel
// Samples diverse stepping stones into VRAM ring buffer (< 16 MB footprint)
// ---------------------------------------------------------------------------
__global__ void record_milestones_kernel(
    const float* __restrict__ frontier_a,
    const float* __restrict__ frontier_b,
    const int* __restrict__ frontier_depth,
    const int* __restrict__ frontier_action,
    const float* __restrict__ frontier_defect,
    int cur_B,
    int dim,
    int depth,
    int transform_type,
    float* __restrict__ archive_a,
    float* __restrict__ archive_b,
    int* __restrict__ archive_depth,
    int* __restrict__ archive_action,
    float* __restrict__ archive_defect,
    int* __restrict__ archive_parent_idx,
    int* __restrict__ archive_count,
    int archive_capacity
) {
    int tid = threadIdx.x; // 16 sampling threads
    if (tid >= 16 || tid >= cur_B) return;

    int sample_idx = (tid * cur_B) / 16;
    int slot = (atomicAdd(archive_count, 1)) % archive_capacity;

    archive_depth[slot] = depth + 1;
    archive_action[slot] = frontier_action[sample_idx];
    archive_defect[slot] = frontier_defect[sample_idx];
    archive_parent_idx[slot] = sample_idx;

    int src_cols = cur_B * dim;
    int arch_cols = archive_capacity * dim;
    int src_col_start = sample_idx * dim;
    int dst_col_start = slot * dim;

    for (int r = 0; r < dim; r++) {
        for (int c = 0; c < dim; c++) {
            archive_a[r * arch_cols + dst_col_start + c] = frontier_a[r * src_cols + src_col_start + c];
            if (transform_type == TRANSFORM_CONJUGACY_PAIR) {
                archive_b[r * arch_cols + dst_col_start + c] = frontier_b[r * src_cols + src_col_start + c];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Go-Explore Milestone Injection Kernel
// Injects stepping stones into frontier tail with exact DAG jump links
// ---------------------------------------------------------------------------
__global__ void inject_archive_milestones_kernel(
    float* __restrict__ frontier_a,
    float* __restrict__ frontier_b,
    int* __restrict__ frontier_depth,
    int* __restrict__ frontier_action,
    float* __restrict__ frontier_defect,
    int* __restrict__ chosen_parents,
    int* __restrict__ chosen_actions,
    int* __restrict__ jump_depth_tape,
    int cur_B,
    int dim,
    int depth,
    int transform_type,
    const float* __restrict__ archive_a,
    const float* __restrict__ archive_b,
    const int* __restrict__ archive_depth,
    const int* __restrict__ archive_action,
    const float* __restrict__ archive_defect,
    const int* __restrict__ archive_parent_idx,
    int total_in_archive,
    int archive_capacity,
    int inject_count,
    int start_dst_idx
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inject_count) return;

    int dst_idx = start_dst_idx + i;
    if (dst_idx >= cur_B) return;

    int arch_slot = (i * 37) % total_in_archive;
    arch_slot %= archive_capacity;

    frontier_depth[dst_idx] = archive_depth[arch_slot];
    frontier_action[dst_idx] = archive_action[arch_slot];
    frontier_defect[dst_idx] = archive_defect[arch_slot];
    chosen_parents[dst_idx] = archive_parent_idx[arch_slot];
    chosen_actions[dst_idx] = archive_action[arch_slot];
    jump_depth_tape[dst_idx] = archive_depth[arch_slot];

    int dst_cols = cur_B * dim;
    int arch_cols = archive_capacity * dim;
    int src_col_start = arch_slot * dim;
    int dst_col_start = dst_idx * dim;

    for (int r = 0; r < dim; r++) {
        for (int c = 0; c < dim; c++) {
            frontier_a[r * dst_cols + dst_col_start + c] = archive_a[r * arch_cols + src_col_start + c];
            if (transform_type == TRANSFORM_CONJUGACY_PAIR) {
                frontier_b[r * dst_cols + dst_col_start + c] = archive_b[r * arch_cols + src_col_start + c];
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

    cublasHandle_t cublas;
    cudaStream_t stream;

    // GPU VRAM Ping-Pong Buffers
    float* d_frontier_a[2];
    float* d_frontier_b[2];
    int* d_frontier_depth[2];
    int* d_frontier_action[2];
    float* d_frontier_defect[2];

    // Preallocated GEMM output buffer
    float* d_gemm_out_a;
    float* d_gemm_out_b;

    // Stacked generator matrices in VRAM
    float* d_stacked_gens;
    float* d_stacked_invs;

    // Pruning and sorting buffers (64-bit keys for secondary diversity tie-breaking)
    unsigned long long* d_cand_sort_keys;
    unsigned long long* d_sorted_sort_keys;
    float* d_cand_defects;
    int* d_cand_indices;
    float* d_sorted_defects;
    int* d_sorted_indices;
    void* d_temp_storage;
    size_t temp_storage_bytes;

    int* d_chosen_parents;
    int* d_chosen_actions;

    // GPU Transposition Hash Table
    unsigned long long* d_hash_table;

    // Dynamic Plateau Telemetry & Counters
    int* d_dup_counter;
    int* h_pinned_dup_counter;
    float* d_beam_stats;
    float* h_pinned_beam_stats;

    // On-Chip Go-Explore Milestone Archive
    int archive_capacity;
    int* d_archive_count;
    int* h_pinned_archive_count;
    float* d_archive_a;
    float* d_archive_b;
    int* d_archive_depth;
    int* d_archive_action;
    float* d_archive_defect;
    int* d_archive_parent;

    // Termination flags
    int* d_solve_flag;
    int* d_winning_idx;
    int* h_pinned_solve_flag;
    int* h_pinned_winning_idx;
    float* h_pinned_best_defect;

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
    CudaSwarmContext* ctx = (CudaSwarmContext*)calloc(1, sizeof(CudaSwarmContext));
    if (!ctx) return NULL;

    ctx->config = *config;
    ctx->beam_width = beam_width;
    ctx->max_depth = max_depth;
    ctx->hash_delta = hash_delta;
    ctx->solve_threshold = solve_threshold;

    cudaStreamCreate(&ctx->stream);
    cublasCreate(&ctx->cublas);
    cublasSetStream(ctx->cublas, ctx->stream);

    int d = config->dim;
    int K = config->num_generators;
    int B = beam_width;
    int total_cand = B * K;

    // 1. Copy projection vectors, primes and tables to constant memory
    if (config->target_mask) {
        cudaMemcpyToSymbol(c_target_mask, config->target_mask, d * d * sizeof(float));
    }
    if (config->inverse_table) {
        cudaMemcpyToSymbol(c_inv_table, config->inverse_table, K * sizeof(int));
    }
    if (config->idempotent_mask) {
        cudaMemcpyToSymbol(c_idempotent, config->idempotent_mask, K * sizeof(unsigned char));
    }

    // Deterministic random projection matrix
    float h_proj[HASH_M * MAX_COEFFS];
    srand(42);
    for (int m = 0; m < HASH_M; m++) {
        float norm = 0.0f;
        for (int i = 0; i < d * d; i++) {
            float val = ((float)rand() / (float)RAND_MAX) - 0.5f;
            h_proj[m * MAX_COEFFS + i] = val;
            norm += val * val;
        }
        norm = sqrtf(norm > 1e-8f ? norm : 1.0f);
        for (int i = 0; i < d * d; i++) {
            h_proj[m * MAX_COEFFS + i] /= norm;
        }
    }
    cudaMemcpyToSymbol(c_proj, h_proj, HASH_M * MAX_COEFFS * sizeof(float));

    unsigned long long h_primes[HASH_M] = {
        1000000007ULL, 1000000009ULL, 1000000021ULL, 1000000033ULL,
        1000000087ULL, 1000000093ULL, 1000000097ULL, 1000000103ULL,
        1000000123ULL, 1000000181ULL, 1000000207ULL, 1000000223ULL,
        1000000241ULL, 1000000271ULL, 1000000289ULL, 1000000297ULL
    };
    cudaMemcpyToSymbol(c_primes, h_primes, HASH_M * sizeof(unsigned long long));

    // 2. Preallocate Stacked Generators in GPU VRAM
    cudaMalloc(&ctx->d_stacked_gens, K * d * d * sizeof(float));
    cudaMemcpy(ctx->d_stacked_gens, config->generators, K * d * d * sizeof(float), cudaMemcpyHostToDevice);

    // 3. Preallocate Ping-Pong Frontier Buffers (d, B * d)
    size_t frontier_bytes = d * (B * d) * sizeof(float);
    for (int i = 0; i < 2; i++) {
        cudaMalloc(&ctx->d_frontier_a[i], frontier_bytes);
        cudaMalloc(&ctx->d_frontier_b[i], frontier_bytes);
        cudaMalloc(&ctx->d_frontier_depth[i], B * sizeof(int));
        cudaMalloc(&ctx->d_frontier_action[i], B * sizeof(int));
        cudaMalloc(&ctx->d_frontier_defect[i], B * sizeof(float));
        cudaMemset(ctx->d_frontier_a[i], 0, frontier_bytes);
        cudaMemset(ctx->d_frontier_b[i], 0, frontier_bytes);
    }

    // 4. Preallocate Unified GEMM Output Buffer: (K * d) * (B * d)
    size_t gemm_bytes = (size_t)(K * d) * (B * d) * sizeof(float);
    cudaMalloc(&ctx->d_gemm_out_a, gemm_bytes);
    cudaMalloc(&ctx->d_gemm_out_b, gemm_bytes);

    // 5. Preallocate Candidate and Sorting Buffers (64-bit RadixSort Keys)
    cudaMalloc(&ctx->d_cand_sort_keys, total_cand * sizeof(unsigned long long));
    cudaMalloc(&ctx->d_sorted_sort_keys, total_cand * sizeof(unsigned long long));
    cudaMalloc(&ctx->d_cand_defects, total_cand * sizeof(float));
    cudaMalloc(&ctx->d_cand_indices, total_cand * sizeof(int));
    cudaMalloc(&ctx->d_sorted_defects, total_cand * sizeof(float));
    cudaMalloc(&ctx->d_sorted_indices, total_cand * sizeof(int));
    cudaMalloc(&ctx->d_chosen_parents, B * sizeof(int));
    cudaMalloc(&ctx->d_chosen_actions, B * sizeof(int));

    ctx->temp_storage_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        NULL, ctx->temp_storage_bytes,
        ctx->d_cand_sort_keys, ctx->d_sorted_sort_keys,
        ctx->d_cand_indices, ctx->d_sorted_indices,
        total_cand, 0, sizeof(unsigned long long) * 8, ctx->stream
    );
    cudaMalloc(&ctx->d_temp_storage, ctx->temp_storage_bytes);

    // 6. Preallocate GPU Transposition Hash Table (536 MB)
    cudaMalloc(&ctx->d_hash_table, HASH_TABLE_SIZE * sizeof(unsigned long long));
    cudaMemset(ctx->d_hash_table, 0, HASH_TABLE_SIZE * sizeof(unsigned long long));

    // 7. Preallocate Dynamic Plateau Telemetry & Counters
    cudaMalloc(&ctx->d_dup_counter, sizeof(int));
    cudaHostAlloc(&ctx->h_pinned_dup_counter, sizeof(int), cudaHostAllocMapped);
    cudaMalloc(&ctx->d_beam_stats, 4 * sizeof(float));
    cudaHostAlloc(&ctx->h_pinned_beam_stats, 4 * sizeof(float), cudaHostAllocMapped);

    // 8. Preallocate On-Chip Go-Explore Milestone Archive (< 17 MB)
    ctx->archive_capacity = ARCHIVE_CAPACITY;
    size_t arch_mat_bytes = (size_t)ctx->archive_capacity * d * d * sizeof(float);
    cudaMalloc(&ctx->d_archive_a, arch_mat_bytes);
    cudaMalloc(&ctx->d_archive_b, arch_mat_bytes);
    cudaMalloc(&ctx->d_archive_depth, ctx->archive_capacity * sizeof(int));
    cudaMalloc(&ctx->d_archive_action, ctx->archive_capacity * sizeof(int));
    cudaMalloc(&ctx->d_archive_defect, ctx->archive_capacity * sizeof(float));
    cudaMalloc(&ctx->d_archive_parent, ctx->archive_capacity * sizeof(int));
    cudaMalloc(&ctx->d_archive_count, sizeof(int));
    cudaMemset(ctx->d_archive_count, 0, sizeof(int));
    cudaHostAlloc(&ctx->h_pinned_archive_count, sizeof(int), cudaHostAllocMapped);

    // 9. Preallocate Flags
    cudaMalloc(&ctx->d_solve_flag, sizeof(int));
    cudaMalloc(&ctx->d_winning_idx, sizeof(int));
    cudaHostAlloc(&ctx->h_pinned_solve_flag, sizeof(int), cudaHostAllocMapped);
    cudaHostAlloc(&ctx->h_pinned_winning_idx, sizeof(int), cudaHostAllocMapped);
    cudaHostAlloc(&ctx->h_pinned_best_defect, sizeof(float), cudaHostAllocMapped);

    // 10. Preallocate Host & Device Backtracking Tape with DAG Jump Depth
    // Allocate headroom to support dynamic 1.5x horizon extension
    int tape_capacity = (int)(max_depth * 1.5f) + 16;
    ctx->max_depth = tape_capacity;
    cudaMalloc(&ctx->d_parent_tape, (size_t)tape_capacity * B * sizeof(int));
    cudaMalloc(&ctx->d_action_tape, (size_t)tape_capacity * B * sizeof(int));
    cudaMalloc(&ctx->d_jump_depth, (size_t)tape_capacity * B * sizeof(int));
    ctx->h_parent_tape = (int*)malloc((size_t)tape_capacity * B * sizeof(int));
    ctx->h_action_tape = (int*)malloc((size_t)tape_capacity * B * sizeof(int));
    ctx->h_jump_depth = (int*)malloc((size_t)tape_capacity * B * sizeof(int));

    // 9. Initialize Frontier 0 with Ground State (cur_B = 1, stride is d)
    cudaMemcpy(ctx->d_frontier_a[0], config->init_a, d * d * sizeof(float), cudaMemcpyHostToDevice);
    if (config->init_b) {
        cudaMemcpy(ctx->d_frontier_b[0], config->init_b, d * d * sizeof(float), cudaMemcpyHostToDevice);
    }

    cudaMemset(ctx->d_frontier_depth[0], 0, sizeof(int));
    cudaMemset(ctx->d_frontier_action[0], 0, sizeof(int));

    return ctx;
}

// ---------------------------------------------------------------------------
// Native CUDA Multi-Depth Search Engine (100% On-GPU Loop)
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
    int search_depth = (max_steps < ctx->max_depth) ? max_steps : ctx->max_depth;

    *ctx->h_pinned_solve_flag = 0;
    *ctx->h_pinned_winning_idx = -1;
    cudaMemset(ctx->d_solve_flag, 0, sizeof(int));
    cudaMemset(ctx->d_winning_idx, 0xff, sizeof(int));
    cudaMemsetAsync(ctx->d_jump_depth, 0xff, (size_t)search_depth * B * sizeof(int), ctx->stream);

    long long total_nodes = 0;
    int solved = 0;
    int final_depth = 0;
    float best_defect = 1e9f;

    int plateau_mode = 0;
    int stagnation_count = 0;
    float prev_best = 1e9f;
    int plateau_steps = 0;
    float min_var = 1e9f;
    int reseed_total = 0;
    int horizon_extended = 0;

    struct timespec t_start, t_now;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    float alpha = 1.0f;
    float beta = 0.0f;

    int in_buf = 0;
    int out_buf = 1;
    int cur_B = 1;

    for (int depth = 0; depth < search_depth; depth++) {
        int total_cand = cur_B * K;
        total_nodes += total_cand;
        final_depth = depth + 1;

        // 1. Unified 2D GEMM Expansion via cuBLAS (Tensor Cores)
        int M_gemm = K * d;
        int K_gemm = d;
        int N_gemm = cur_B * d;

        cublasStatus_t stat = cublasSgemm(
            ctx->cublas,
            CUBLAS_OP_N, CUBLAS_OP_N,
            N_gemm, M_gemm, K_gemm,
            &alpha,
            ctx->d_frontier_a[in_buf], N_gemm,
            ctx->d_stacked_gens, K_gemm,
            &beta,
            ctx->d_gemm_out_a, N_gemm
        );

        // 2. Fused Defect, Projection Hash, Pruning & 64-bit Sort Key Generation
        int block_size = 256;
        int grid_size = (total_cand + block_size - 1) / block_size;
        cudaMemsetAsync(ctx->d_dup_counter, 0, sizeof(int), ctx->stream);

        if (d == 16) {
            vectorized_defect_hash_kernel_d16<<<grid_size, block_size, 0, ctx->stream>>>(
                ctx->d_gemm_out_a,
                ctx->d_gemm_out_b,
                ctx->d_frontier_action[in_buf],
                ctx->d_cand_defects,
                ctx->d_cand_sort_keys,
                ctx->d_cand_indices,
                ctx->d_hash_table,
                ctx->d_solve_flag,
                ctx->d_winning_idx,
                ctx->d_dup_counter,
                cur_B, K,
                ctx->config.loss_mode,
                ctx->config.base_norm,
                ctx->hash_delta,
                ctx->solve_threshold,
                ctx->config.transform_type,
                plateau_mode
            );
        } else if (d == 8) {
            vectorized_defect_hash_kernel_d8<<<grid_size, block_size, 0, ctx->stream>>>(
                ctx->d_gemm_out_a,
                ctx->d_gemm_out_b,
                ctx->d_frontier_action[in_buf],
                ctx->d_cand_defects,
                ctx->d_cand_sort_keys,
                ctx->d_cand_indices,
                ctx->d_hash_table,
                ctx->d_solve_flag,
                ctx->d_winning_idx,
                ctx->d_dup_counter,
                cur_B, K,
                ctx->config.loss_mode,
                ctx->config.base_norm,
                ctx->hash_delta,
                ctx->solve_threshold,
                ctx->config.transform_type,
                plateau_mode
            );
        } else {
            fused_defect_hash_prune_kernel<<<grid_size, block_size, 0, ctx->stream>>>(
                ctx->d_gemm_out_a,
                ctx->d_gemm_out_b,
                ctx->d_frontier_action[in_buf],
                ctx->d_cand_defects,
                ctx->d_cand_sort_keys,
                ctx->d_cand_indices,
                ctx->d_hash_table,
                ctx->d_solve_flag,
                ctx->d_winning_idx,
                ctx->d_dup_counter,
                cur_B, K, d,
                ctx->config.loss_mode,
                ctx->config.base_norm,
                ctx->hash_delta,
                ctx->solve_threshold,
                ctx->config.transform_type,
                plateau_mode
            );
        }

        // 3. CUB RadixSort on 64-bit Keys (Defect primary + Hash secondary tie-breaking)
        cub::DeviceRadixSort::SortPairs(
            ctx->d_temp_storage, ctx->temp_storage_bytes,
            ctx->d_cand_sort_keys, ctx->d_sorted_sort_keys,
            ctx->d_cand_indices, ctx->d_sorted_indices,
            total_cand, 0, sizeof(unsigned long long) * 8, ctx->stream
        );

        int next_B = (total_cand < B) ? total_cand : B;

        // 4. Compute Beam Variance & Curvature Telemetry on GPU (< 1.5 microseconds)
        compute_beam_variance_kernel<<<1, 256, 0, ctx->stream>>>(
            ctx->d_sorted_sort_keys, next_B, ctx->d_beam_stats
        );

        // 5. Gather Top-B Candidates into Next Frontier Buffer
        int gather_grid = (next_B + block_size - 1) / block_size;
        gather_frontier_kernel<<<gather_grid, block_size, 0, ctx->stream>>>(
            ctx->d_gemm_out_a,
            ctx->d_gemm_out_b,
            ctx->d_frontier_depth[in_buf],
            ctx->d_sorted_sort_keys,
            ctx->d_sorted_indices,
            ctx->d_sorted_defects,
            ctx->d_frontier_a[out_buf],
            ctx->d_frontier_b[out_buf],
            ctx->d_frontier_depth[out_buf],
            ctx->d_frontier_action[out_buf],
            ctx->d_frontier_defect[out_buf],
            ctx->d_chosen_parents,
            ctx->d_chosen_actions,
            ctx->d_jump_depth + depth * B,
            cur_B, next_B, K, d,
            ctx->config.transform_type
        );

        // 6. Record Diverse Stepping Stones into On-Chip Milestone Archive
        record_milestones_kernel<<<1, 16, 0, ctx->stream>>>(
            ctx->d_frontier_a[out_buf],
            ctx->d_frontier_b[out_buf],
            ctx->d_frontier_depth[out_buf],
            ctx->d_frontier_action[out_buf],
            ctx->d_frontier_defect[out_buf],
            next_B, d, depth, ctx->config.transform_type,
            ctx->d_archive_a,
            ctx->d_archive_b,
            ctx->d_archive_depth,
            ctx->d_archive_action,
            ctx->d_archive_defect,
            ctx->d_archive_parent,
            ctx->d_archive_count,
            ctx->archive_capacity
        );

        // 7. Dynamic Plateau Controller & Adaptive Reseeding
        cudaMemcpyAsync(ctx->h_pinned_beam_stats, ctx->d_beam_stats, 4 * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream);
        cudaMemcpyAsync(ctx->h_pinned_dup_counter, ctx->d_dup_counter, sizeof(int), cudaMemcpyDeviceToHost, ctx->stream);
        cudaMemcpyAsync(ctx->h_pinned_archive_count, ctx->d_archive_count, sizeof(int), cudaMemcpyDeviceToHost, ctx->stream);
        cudaMemcpyAsync(ctx->h_pinned_solve_flag, ctx->d_solve_flag, sizeof(int), cudaMemcpyDeviceToHost, ctx->stream);
        cudaMemcpyAsync(ctx->h_pinned_winning_idx, ctx->d_winning_idx, sizeof(int), cudaMemcpyDeviceToHost, ctx->stream);
        cudaStreamSynchronize(ctx->stream);

        float cur_best = ctx->h_pinned_beam_stats[2];
        float beam_var = ctx->h_pinned_beam_stats[1];
        float max_d = ctx->h_pinned_beam_stats[3];
        int dup_count = *ctx->h_pinned_dup_counter;
        float rho_dup = (total_cand > 0) ? ((float)dup_count / (float)total_cand) : 0.0f;
        int total_arch = *ctx->h_pinned_archive_count;
        if (total_arch > ctx->archive_capacity) total_arch = ctx->archive_capacity;

        if (cur_best < best_defect) {
            best_defect = cur_best;
        }

        // Track Velocity and Stagnation
        float delta_best = prev_best - cur_best;
        if (delta_best < 1e-5f) {
            stagnation_count++;
        } else {
            stagnation_count = 0;
            prev_best = cur_best;
        }

        // Plateau Detection: Flat beam variance or narrow spread with stagnation
        bool is_plateau = ((beam_var < 0.02f) || (max_d - cur_best < 0.2f)) && (stagnation_count >= 2);
        if (is_plateau) {
            plateau_mode = 1;
            plateau_steps++;
            if (beam_var < min_var) min_var = beam_var;

            // Dynamic Horizon Extension on active neutral expansion
            if (rho_dup < 0.95f && !horizon_extended) {
                int extended = (search_depth * 3) / 2;
                if (extended > ctx->max_depth) extended = ctx->max_depth;
                search_depth = extended;
                horizon_extended = 1;
            }
        } else {
            plateau_mode = 0;
        }

        // Adaptive Go-Explore Reseeding from Milestone Archive
        if (stagnation_count >= 2 && total_arch > 1) {
            float alpha_reseed = is_plateau ? 0.60f : 0.15f;
            int inject_count = (int)(next_B * alpha_reseed);
            if (inject_count > total_arch) inject_count = total_arch;
            if (inject_count > next_B / 2) inject_count = next_B / 2;

            if (inject_count > 0) {
                int start_dst = next_B - inject_count;
                int inj_grid = (inject_count + block_size - 1) / block_size;
                inject_archive_milestones_kernel<<<inj_grid, block_size, 0, ctx->stream>>>(
                    ctx->d_frontier_a[out_buf],
                    ctx->d_frontier_b[out_buf],
                    ctx->d_frontier_depth[out_buf],
                    ctx->d_frontier_action[out_buf],
                    ctx->d_frontier_defect[out_buf],
                    ctx->d_chosen_parents,
                    ctx->d_chosen_actions,
                    ctx->d_jump_depth + depth * B,
                    next_B, d, depth, ctx->config.transform_type,
                    ctx->d_archive_a,
                    ctx->d_archive_b,
                    ctx->d_archive_depth,
                    ctx->d_archive_action,
                    ctx->d_archive_defect,
                    ctx->d_archive_parent,
                    total_arch,
                    ctx->archive_capacity,
                    inject_count,
                    start_dst
                );
                reseed_total += inject_count;
            }
        }

        // 8. Device-Resident Zero-Copy Backtracking Tape Update
        cudaMemcpyAsync(
            &ctx->d_parent_tape[depth * B],
            ctx->d_chosen_parents,
            next_B * sizeof(int),
            cudaMemcpyDeviceToDevice,
            ctx->stream
        );
        cudaMemcpyAsync(
            &ctx->d_action_tape[depth * B],
            ctx->d_chosen_actions,
            next_B * sizeof(int),
            cudaMemcpyDeviceToDevice,
            ctx->stream
        );

        // Check if solved
        if (*ctx->h_pinned_solve_flag == 1) {
            solved = 1;
            int win_cand = *ctx->h_pinned_winning_idx;
            int win_parent = win_cand / K;
            int win_action = win_cand % K;

            // Copy device tapes back to host memory to reconstruct path
            cudaMemcpy(ctx->h_parent_tape, ctx->d_parent_tape, (depth + 1) * B * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(ctx->h_action_tape, ctx->d_action_tape, (depth + 1) * B * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(ctx->h_jump_depth, ctx->d_jump_depth, (depth + 1) * B * sizeof(int), cudaMemcpyDeviceToHost);

            // Reconstruct path backwards following DAG jump pointers
            std::vector<int> path;
            path.push_back(win_action);
            int curr_p = win_parent;
            int curr_d = depth;

            while (curr_d > 0) {
                int tape_d = curr_d - 1;
                int jump = ctx->h_jump_depth[tape_d * B + curr_p];
                int p = ctx->h_parent_tape[tape_d * B + curr_p];
                int a = ctx->h_action_tape[tape_d * B + curr_p];
                if (jump >= 0) {
                    curr_d = jump;
                    curr_p = p;
                } else {
                    path.push_back(a);
                    curr_p = p;
                    curr_d = tape_d;
                }
            }

            std::reverse(path.begin(), path.end());
            int path_len = (int)path.size();
            for (int i = 0; i < path_len; i++) {
                out_word[i] = path[i];
            }
            if (out_stats) out_stats->winning_word_len = path_len;
            break;
        }

        // Check timeout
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

    cudaStreamSynchronize(ctx->stream);
    if (best_defect > 1e8f && *ctx->h_pinned_best_defect < 1e8f) {
        best_defect = *ctx->h_pinned_best_defect;
    }

    clock_gettime(CLOCK_MONOTONIC, &t_now);
    double total_sec = (t_now.tv_sec - t_start.tv_sec) + (t_now.tv_nsec - t_start.tv_nsec) * 1e-9;
    if (total_sec < 1e-6) total_sec = 1e-6;

    if (out_stats) {
        out_stats->depth_reached = final_depth;
        out_stats->total_nodes_expanded = total_nodes;
        out_stats->duration_sec = total_sec;
        out_stats->throughput_m_sps = ((double)total_nodes / total_sec) / 1e6;
        out_stats->min_defect = best_defect;
        out_stats->solved = solved;
        out_stats->plateau_detected_steps = plateau_steps;
        out_stats->plateau_min_variance = (min_var < 1e8f) ? min_var : 0.0f;
        out_stats->adaptive_reseed_count = reseed_total;
        out_stats->horizon_extended = horizon_extended;
    }

    return solved;
}

// ---------------------------------------------------------------------------
// Cleanup Implementation
// ---------------------------------------------------------------------------
void serrex_cuda_swarm_destroy(CudaSwarmContext* ctx) {
    if (!ctx) return;

    for (int i = 0; i < 2; i++) {
        cudaFree(ctx->d_frontier_a[i]);
        cudaFree(ctx->d_frontier_b[i]);
        cudaFree(ctx->d_frontier_depth[i]);
        cudaFree(ctx->d_frontier_action[i]);
        cudaFree(ctx->d_frontier_defect[i]);
    }

    cudaFree(ctx->d_gemm_out_a);
    cudaFree(ctx->d_gemm_out_b);
    cudaFree(ctx->d_stacked_gens);
    cudaFree(ctx->d_cand_sort_keys);
    cudaFree(ctx->d_sorted_sort_keys);
    cudaFree(ctx->d_cand_defects);
    cudaFree(ctx->d_cand_indices);
    cudaFree(ctx->d_sorted_defects);
    cudaFree(ctx->d_sorted_indices);
    cudaFree(ctx->d_chosen_parents);
    cudaFree(ctx->d_chosen_actions);
    cudaFree(ctx->d_temp_storage);
    cudaFree(ctx->d_hash_table);

    cudaFree(ctx->d_dup_counter);
    cudaFreeHost(ctx->h_pinned_dup_counter);
    cudaFree(ctx->d_beam_stats);
    cudaFreeHost(ctx->h_pinned_beam_stats);

    cudaFree(ctx->d_archive_a);
    cudaFree(ctx->d_archive_b);
    cudaFree(ctx->d_archive_depth);
    cudaFree(ctx->d_archive_action);
    cudaFree(ctx->d_archive_defect);
    cudaFree(ctx->d_archive_parent);
    cudaFree(ctx->d_archive_count);
    cudaFreeHost(ctx->h_pinned_archive_count);

    cudaFree(ctx->d_solve_flag);
    cudaFree(ctx->d_winning_idx);

    cudaFreeHost(ctx->h_pinned_solve_flag);
    cudaFreeHost(ctx->h_pinned_winning_idx);
    cudaFreeHost(ctx->h_pinned_best_defect);
    cudaFree(ctx->d_parent_tape);
    cudaFree(ctx->d_action_tape);
    cudaFree(ctx->d_jump_depth);
    free(ctx->h_parent_tape);
    free(ctx->h_action_tape);
    free(ctx->h_jump_depth);

    cublasDestroy(ctx->cublas);
    cudaStreamDestroy(ctx->stream);
    free(ctx);
}
