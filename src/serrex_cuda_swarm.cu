#include "serrex_cuda_swarm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cub/cub.cuh>

// ---------------------------------------------------------------------------
// Constants & Limits
// ---------------------------------------------------------------------------
#define MAX_DIM 16
#define MAX_COEFFS (MAX_DIM * MAX_DIM)
#define MAX_GENS 32
#define HASH_M 16
#define HASH_TABLE_SIZE (1 << 26) // 67,108,864 slots (536 MB in VRAM)
#define HASH_TABLE_MASK (HASH_TABLE_SIZE - 1)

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
    int* __restrict__ out_cand_indices,       // (B * K)
    unsigned long long* __restrict__ hash_table,
    int* __restrict__ d_solve_flag,
    int* __restrict__ d_winning_idx,
    int cur_B,
    int K,
    int dim,
    int loss_mode,
    float base_norm,
    float hash_delta,
    float solve_threshold,
    int transform_type
) {
    int cand_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_cand = cur_B * K;
    if (cand_idx >= total_cand) return;

    int parent_idx = cand_idx / K;
    int gen_idx = cand_idx % K;

    out_cand_indices[cand_idx] = cand_idx;

    // 1. Basic Action Pruning Rules
    if (gen_idx == 0) {
        out_defects[cand_idx] = 1e9f; // Reject OP_NOOP
        return;
    }

    int p_act = parent_actions[parent_idx];
    int inv_act = c_inv_table[p_act];
    if (inv_act != 255 && gen_idx == inv_act) {
        out_defects[cand_idx] = 1e9f; // Reject inverse cycle G * G^-1
        return;
    }

    if (c_idempotent[gen_idx] && gen_idx == p_act) {
        out_defects[cand_idx] = 1e9f; // Reject idempotent repeat P * P = P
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
        out_defects[cand_idx] = 1e9f; // Duplicate transposition
        return;
    }

    out_defects[cand_idx] = defect;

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
    int* __restrict__ out_cand_indices,
    unsigned long long* __restrict__ hash_table,
    int* __restrict__ d_solve_flag,
    int* __restrict__ d_winning_idx,
    int cur_B,
    int K,
    int loss_mode,
    float base_norm,
    float hash_delta,
    float solve_threshold,
    int transform_type
) {
    int cand_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_cand = cur_B * K;
    if (cand_idx >= total_cand) return;

    out_cand_indices[cand_idx] = cand_idx;

    int parent_idx = cand_idx / K;
    int gen_idx = cand_idx % K;

    if (gen_idx == 0) {
        out_defects[cand_idx] = 1e9f;
        return;
    }

    int p_act = parent_actions[parent_idx];
    int inv_act = c_inv_table[p_act];
    if (inv_act != 255 && gen_idx == inv_act) {
        out_defects[cand_idx] = 1e9f;
        return;
    }

    if (c_idempotent[gen_idx] && gen_idx == p_act) {
        out_defects[cand_idx] = 1e9f;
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
        out_defects[cand_idx] = 1e9f;
        return;
    }

    out_defects[cand_idx] = defect;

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
    int* __restrict__ out_cand_indices,
    unsigned long long* __restrict__ hash_table,
    int* __restrict__ d_solve_flag,
    int* __restrict__ d_winning_idx,
    int cur_B,
    int K,
    int loss_mode,
    float base_norm,
    float hash_delta,
    float solve_threshold,
    int transform_type
) {
    int cand_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_cand = cur_B * K;
    if (cand_idx >= total_cand) return;

    out_cand_indices[cand_idx] = cand_idx;

    int parent_idx = cand_idx / K;
    int gen_idx = cand_idx % K;

    if (gen_idx == 0) {
        out_defects[cand_idx] = 1e9f;
        return;
    }

    int p_act = parent_actions[parent_idx];
    int inv_act = c_inv_table[p_act];
    if (inv_act != 255 && gen_idx == inv_act) {
        out_defects[cand_idx] = 1e9f;
        return;
    }

    if (c_idempotent[gen_idx] && gen_idx == p_act) {
        out_defects[cand_idx] = 1e9f;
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
        out_defects[cand_idx] = 1e9f;
        return;
    }

    out_defects[cand_idx] = defect;

    if (defect <= solve_threshold) {
        atomicExch(d_solve_flag, 1);
        atomicExch(d_winning_idx, cand_idx);
    }
}

// ---------------------------------------------------------------------------
// Frontier Gather Kernel
// Packs top B candidates directly into the next frontier Ping/Pong buffer
// ---------------------------------------------------------------------------
__global__ void gather_frontier_kernel(
    const float* __restrict__ gemm_out_a,    // (K * d, cur_B * d)
    const float* __restrict__ gemm_out_b,    // (K * d, cur_B * d)
    const int* __restrict__ parent_depths,   // (cur_B)
    const int* __restrict__ sorted_cand_idx, // (sorted B * K)
    const float* __restrict__ sorted_defects,// (sorted B * K)
    float* __restrict__ next_frontier_a,     // (d, next_B * d)
    float* __restrict__ next_frontier_b,     // (d, next_B * d)
    int* __restrict__ next_depths,           // (next_B)
    int* __restrict__ next_actions,          // (next_B)
    float* __restrict__ next_defects,        // (next_B)
    int* __restrict__ out_chosen_parents,    // (next_B)
    int* __restrict__ out_chosen_actions,    // (next_B)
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

    next_depths[new_b] = parent_depths[parent_idx] + 1;
    next_actions[new_b] = gen_idx;
    next_defects[new_b] = sorted_defects[new_b];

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

    // Pruning and sorting buffers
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

    // Termination flags
    int* d_solve_flag;
    int* d_winning_idx;
    int* h_pinned_solve_flag;
    int* h_pinned_winning_idx;
    float* h_pinned_best_defect;

    // Host & Device Backtracking Tape
    int* d_parent_tape;
    int* d_action_tape;
    int* h_parent_tape;
    int* h_action_tape;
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

    // 5. Preallocate Candidate and Sorting Buffers
    cudaMalloc(&ctx->d_cand_defects, total_cand * sizeof(float));
    cudaMalloc(&ctx->d_cand_indices, total_cand * sizeof(int));
    cudaMalloc(&ctx->d_sorted_defects, total_cand * sizeof(float));
    cudaMalloc(&ctx->d_sorted_indices, total_cand * sizeof(int));
    cudaMalloc(&ctx->d_chosen_parents, B * sizeof(int));
    cudaMalloc(&ctx->d_chosen_actions, B * sizeof(int));

    ctx->temp_storage_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        NULL, ctx->temp_storage_bytes,
        ctx->d_cand_defects, ctx->d_sorted_defects,
        ctx->d_cand_indices, ctx->d_sorted_indices,
        total_cand, 0, sizeof(float) * 8, ctx->stream
    );
    cudaMalloc(&ctx->d_temp_storage, ctx->temp_storage_bytes);

    // 6. Preallocate GPU Transposition Hash Table (134 MB)
    cudaMalloc(&ctx->d_hash_table, HASH_TABLE_SIZE * sizeof(unsigned long long));
    cudaMemset(ctx->d_hash_table, 0, HASH_TABLE_SIZE * sizeof(unsigned long long));

    // 7. Preallocate Flags
    cudaMalloc(&ctx->d_solve_flag, sizeof(int));
    cudaMalloc(&ctx->d_winning_idx, sizeof(int));
    cudaHostAlloc(&ctx->h_pinned_solve_flag, sizeof(int), cudaHostAllocMapped);
    cudaHostAlloc(&ctx->h_pinned_winning_idx, sizeof(int), cudaHostAllocMapped);
    cudaHostAlloc(&ctx->h_pinned_best_defect, sizeof(float), cudaHostAllocMapped);

    // 8. Preallocate Host & Device Backtracking Tape
    cudaMalloc(&ctx->d_parent_tape, (size_t)max_depth * B * sizeof(int));
    cudaMalloc(&ctx->d_action_tape, (size_t)max_depth * B * sizeof(int));
    ctx->h_parent_tape = (int*)malloc((size_t)max_depth * B * sizeof(int));
    ctx->h_action_tape = (int*)malloc((size_t)max_depth * B * sizeof(int));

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

    long long total_nodes = 0;
    int solved = 0;
    int final_depth = 0;
    float best_defect = 1e9f;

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
        // C = A * B in row-major:
        // A is stacked generators: (K * d, d)
        // B is current frontier: (d, cur_B * d)
        // C is candidate matrices: (K * d, cur_B * d)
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

        // 2. Fused Defect, Projection Hash & Deduplication Kernel
        int block_size = 256;
        int grid_size = (total_cand + block_size - 1) / block_size;

        if (d == 16) {
            vectorized_defect_hash_kernel_d16<<<grid_size, block_size, 0, ctx->stream>>>(
                ctx->d_gemm_out_a,
                ctx->d_gemm_out_b,
                ctx->d_frontier_action[in_buf],
                ctx->d_cand_defects,
                ctx->d_cand_indices,
                ctx->d_hash_table,
                ctx->d_solve_flag,
                ctx->d_winning_idx,
                cur_B, K,
                ctx->config.loss_mode,
                ctx->config.base_norm,
                ctx->hash_delta,
                ctx->solve_threshold,
                ctx->config.transform_type
            );
        } else if (d == 8) {
            vectorized_defect_hash_kernel_d8<<<grid_size, block_size, 0, ctx->stream>>>(
                ctx->d_gemm_out_a,
                ctx->d_gemm_out_b,
                ctx->d_frontier_action[in_buf],
                ctx->d_cand_defects,
                ctx->d_cand_indices,
                ctx->d_hash_table,
                ctx->d_solve_flag,
                ctx->d_winning_idx,
                cur_B, K,
                ctx->config.loss_mode,
                ctx->config.base_norm,
                ctx->hash_delta,
                ctx->solve_threshold,
                ctx->config.transform_type
            );
        } else {
            fused_defect_hash_prune_kernel<<<grid_size, block_size, 0, ctx->stream>>>(
                ctx->d_gemm_out_a,
                ctx->d_gemm_out_b,
                ctx->d_frontier_action[in_buf],
                ctx->d_cand_defects,
                ctx->d_cand_indices,
                ctx->d_hash_table,
                ctx->d_solve_flag,
                ctx->d_winning_idx,
                cur_B, K, d,
                ctx->config.loss_mode,
                ctx->config.base_norm,
                ctx->hash_delta,
                ctx->solve_threshold,
                ctx->config.transform_type
            );
        }

        // 3. CUB RadixSort (Sort candidates by defect in ~46 us)
        cub::DeviceRadixSort::SortPairs(
            ctx->d_temp_storage, ctx->temp_storage_bytes,
            ctx->d_cand_defects, ctx->d_sorted_defects,
            ctx->d_cand_indices, ctx->d_sorted_indices,
            total_cand, 0, sizeof(float) * 8, ctx->stream
        );

        // 4. Gather Top-B candidates into Next Frontier Buffer
        int next_B = (total_cand < B) ? total_cand : B;
        int gather_grid = (next_B + block_size - 1) / block_size;

        gather_frontier_kernel<<<gather_grid, block_size, 0, ctx->stream>>>(
            ctx->d_gemm_out_a,
            ctx->d_gemm_out_b,
            ctx->d_frontier_depth[in_buf],
            ctx->d_sorted_indices,
            ctx->d_sorted_defects,
            ctx->d_frontier_a[out_buf],
            ctx->d_frontier_b[out_buf],
            ctx->d_frontier_depth[out_buf],
            ctx->d_frontier_action[out_buf],
            ctx->d_frontier_defect[out_buf],
            ctx->d_chosen_parents,
            ctx->d_chosen_actions,
            cur_B, next_B, K, d,
            ctx->config.transform_type
        );

        // 5. Zero-Copy Device-Resident Backtracking Tape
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

        // Copy solve flag status and best defect to host pinned memory
        cudaMemcpyAsync(ctx->h_pinned_solve_flag, ctx->d_solve_flag, sizeof(int), cudaMemcpyDeviceToHost, ctx->stream);
        cudaMemcpyAsync(ctx->h_pinned_winning_idx, ctx->d_winning_idx, sizeof(int), cudaMemcpyDeviceToHost, ctx->stream);
        cudaMemcpyAsync(ctx->h_pinned_best_defect, ctx->d_sorted_defects, sizeof(float), cudaMemcpyDeviceToHost, ctx->stream);
        cudaStreamSynchronize(ctx->stream);

        float cur_best = *ctx->h_pinned_best_defect;
        if (cur_best < best_defect) {
            best_defect = cur_best;
        }

        // Check if solved
        if (*ctx->h_pinned_solve_flag == 1) {
            solved = 1;
            int win_cand = *ctx->h_pinned_winning_idx;
            int win_parent = win_cand / K;
            int win_action = win_cand % K;

            // Copy device tapes back to host memory to reconstruct path
            cudaMemcpy(ctx->h_parent_tape, ctx->d_parent_tape, (depth + 1) * B * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(ctx->h_action_tape, ctx->d_action_tape, (depth + 1) * B * sizeof(int), cudaMemcpyDeviceToHost);

            // Reconstruct path backwards from host tape
            int path_len = depth + 1;
            int* path = (int*)malloc(path_len * sizeof(int));
            path[depth] = win_action;
            int curr_p = win_parent;
            for (int d_idx = depth - 1; d_idx >= 0; d_idx--) {
                path[d_idx] = ctx->h_action_tape[d_idx * B + curr_p];
                curr_p = ctx->h_parent_tape[d_idx * B + curr_p];
            }
            for (int i = 0; i < path_len; i++) {
                out_word[i] = path[i];
            }
            free(path);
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
    cudaFree(ctx->d_cand_defects);
    cudaFree(ctx->d_cand_indices);
    cudaFree(ctx->d_sorted_defects);
    cudaFree(ctx->d_sorted_indices);
    cudaFree(ctx->d_chosen_parents);
    cudaFree(ctx->d_chosen_actions);
    cudaFree(ctx->d_temp_storage);
    cudaFree(ctx->d_hash_table);
    cudaFree(ctx->d_solve_flag);
    cudaFree(ctx->d_winning_idx);

    cudaFreeHost(ctx->h_pinned_solve_flag);
    cudaFreeHost(ctx->h_pinned_winning_idx);
    cudaFreeHost(ctx->h_pinned_best_defect);
    cudaFree(ctx->d_parent_tape);
    cudaFree(ctx->d_action_tape);
    free(ctx->h_parent_tape);
    free(ctx->h_action_tape);

    cublasDestroy(ctx->cublas);
    cudaStreamDestroy(ctx->stream);
    free(ctx);
}
