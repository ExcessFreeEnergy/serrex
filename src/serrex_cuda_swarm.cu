#include "serrex.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cub/cub.cuh>
#include <vector>
#include <algorithm>

// ---------------------------------------------------------------------------
// CUDA Swarm Limits & Constants
// ---------------------------------------------------------------------------
#define MAX_VEC_DIM 256
#define MAX_MAT_DIM 64
#define MAX_GENS 64
#define HASH_M 16
#define ARCHIVE_CAPACITY 8192
#define EVENT_RING_SIZE 4
#define PRUNED_KEY 0x7F80000000000000ULL

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t _err = (call);                                             \
        if (_err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d: %s (%d)\n",                     \
                    __FILE__, __LINE__, cudaGetErrorString(_err), (int)_err);  \
            return NULL;                                                       \
        }                                                                      \
    } while (0)

#define CHECK_CUDA_INT(call)                                                   \
    do {                                                                       \
        cudaError_t _err = (call);                                             \
        if (_err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d: %s (%d)\n",                     \
                    __FILE__, __LINE__, cudaGetErrorString(_err), (int)_err);  \
            return 0;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_CUBLAS(call)                                                     \
    do {                                                                       \
        cublasStatus_t _st = (call);                                           \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                    \
            fprintf(stderr, "cuBLAS error %s:%d: status %d\n",                 \
                    __FILE__, __LINE__, (int)_st);                             \
            return NULL;                                                       \
        }                                                                      \
    } while (0)

#define CHECK_CUBLAS_INT(call)                                                 \
    do {                                                                       \
        cublasStatus_t _st = (call);                                           \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                    \
            fprintf(stderr, "cuBLAS error %s:%d: status %d\n",                 \
                    __FILE__, __LINE__, (int)_st);                             \
            return 0;                                                          \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Deterministic 64-bit Mixing & Random Projection Multipliers
// ---------------------------------------------------------------------------
__host__ __device__ inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ inline uint32_t hash_murmur32(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return (uint32_t)k;
}

__device__ inline uint64_t proj_multiplier(int m) {
    static constexpr uint64_t kMultipliers[HASH_M] = {
        0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL,
        0x94d049bb133111ebULL, 0xff51afd7ed558ccdULL,
        0xc4ceb9fe1a85ec53ULL, 0x2545f4914f6cdd1dULL,
        0x5851f42d4c957f2dULL, 0x14057b7ef767814fULL,
        0x27d4eb2f165667c5ULL, 0x85ebca77c2b2ae63ULL,
        0x9e3779b185ebca87ULL, 0xc2b2ae3d27d4eb4fULL,
        0x165667b19e3779f9ULL, 0x85ebca87c2b2ae3dULL,
        0xd6e8feb86659fd93ULL, 0xa0761d6478bd642fULL
    };
    return kMultipliers[m];
}

// ---------------------------------------------------------------------------
// Per-Context Device Parameters & Winner/Controller State
// ---------------------------------------------------------------------------
struct SwarmDeviceParams {
    const float* target_mask;
    const float* proj;
    const int* inv_table;
    const unsigned char* idempotent;
    const uint64_t* env_salts;
    const unsigned char* gen_vecs;
    const unsigned char* target_vec;
    const float* stacked_gens;
    const float* gen_invs;
    unsigned long long* hash_table;
    size_t env_hash_size;
    size_t env_hash_mask;
    int num_envs;
    int B;
    int K;
    int dim;
    int transform_type;
    int loss_mode;
    int target_rank;
    float base_norm;
    float hash_delta;
    float solve_threshold;
    float base_archive_ratio;
    int base_stagnation_limit;
    int archive_capacity;
    int has_b;
};

struct DeviceWinnerState {
    int any_solved;
    int winning_env;
    int winning_idx;
    int winning_depth;
    float winning_defect;
    int any_horizon_extended;
};

struct GpuControllerState {
    float prev_best;
    float best_defect;
    float beam_var;
    float min_var;
    int stagnation_count;
    int plateau_mode;
    int plateau_steps;
    int reseed_count;
    int active_normal_count;
    int total_reseeds;
    int arch_count_snapshot;
    int horizon_extended;
    int stratum_flushes;
    int stratum_transition;
    unsigned int hash_epoch;
};

// ---------------------------------------------------------------------------
// Helpers: Clamping, Key Packing, Winner Recording, Epoch Hash Table
// ---------------------------------------------------------------------------
__device__ inline float clamp_nonneg(float x) {
    return (x <= 0.0f) ? 0.0f : x;
}

__device__ inline unsigned long long pack_sort_key(float defect, uint64_t h, uint64_t env_salt) {
    float d_clean = clamp_nonneg(defect);
    unsigned int defect_bits = __float_as_uint(d_clean);
    uint64_t mixed = splitmix64(h ^ env_salt);
    unsigned int tie = (unsigned int)(mixed ^ (mixed >> 32));
    return (((unsigned long long)defect_bits) << 32) | (unsigned long long)tie;
}

__device__ inline void record_solution(
    float defect,
    int env_id,
    int cand_in_env,
    int depth,
    int* __restrict__ d_solve_flags,
    float* __restrict__ d_best_defects,
    DeviceWinnerState* __restrict__ d_winner
) {
    atomicExch(&d_solve_flags[env_id], 1);
    if (d_best_defects) {
        d_best_defects[env_id] = clamp_nonneg(defect);
    }
    if (atomicCAS(&d_winner->any_solved, 0, 1) == 0) {
        d_winner->winning_env = env_id;
        d_winner->winning_idx = cand_in_env;
        d_winner->winning_depth = depth;
        d_winner->winning_defect = clamp_nonneg(defect);
    }
}

__device__ inline bool gpu_hash_insert(
    unsigned long long* __restrict__ table,
    size_t env_hash_size,
    size_t env_hash_mask,
    uint64_t h,
    unsigned int epoch,
    int env_id
) {
    if (h == 0ULL) h = 1ULL;
    uint64_t tag = ((uint64_t)(epoch & 0xFFFFu)) << 48;
    unsigned long long entry = (unsigned long long)(tag | (h & 0x0000FFFFFFFFFFFFULL));
    uint32_t slot = hash_murmur32(h);
    unsigned long long* env_table = table + (size_t)env_id * env_hash_size;

    for (int probe = 0; probe < 32; probe++) {
        size_t cur = ((size_t)slot + (size_t)probe) & env_hash_mask;
        unsigned long long expected = 0ULL;
        for (int attempt = 0; attempt < 4; attempt++) {
            unsigned long long old = atomicCAS(&env_table[cur], expected, entry);
            if (old == expected) {
                return true;
            }
            if (old == entry) {
                return false;
            }
            if ((old >> 48) == (unsigned long long)(epoch & 0xFFFFu)) {
                break;
            }
            expected = old;
        }
    }
    return false;
}

__device__ inline bool is_action_pruned(
    int gen_idx,
    int p_act,
    const SwarmDeviceParams& params
) {
    if (gen_idx == 0) return true;
    int inv_act = params.inv_table[p_act];
    if (inv_act != NO_INVERSE && gen_idx == inv_act) return true;
    if (params.idempotent[gen_idx] && gen_idx == p_act) return true;
    if (params.transform_type == TRANSFORM_CONJUGACY_PAIR && params.gen_invs == nullptr) {
        int g_inv = params.inv_table[gen_idx];
        if (g_inv < 0 || g_inv >= params.K || g_inv == NO_INVERSE) return true;
    }
    return false;
}

__device__ inline const float* get_inv_gen_ptr(
    int gen_idx,
    const float* stacked_gens,
    const float* gen_invs,
    const int* inv_table,
    int dim
) {
    if (gen_invs != nullptr) {
        return gen_invs + (size_t)gen_idx * (size_t)(dim * dim);
    }
    int inv_idx = inv_table[gen_idx];
    return stacked_gens + (size_t)inv_idx * (size_t)(dim * dim);
}

// ---------------------------------------------------------------------------
// Path 1: Warp-Cooperative Transition Vector Kernel (0 B Local Stack Frame)
// Supports d <= 32 (pure register shuffles), 32 < d <= 64, and 64 < d <= 256.
// ---------------------------------------------------------------------------
template <int MAX_D, int LOSS_MODE>
__global__ void warp_transition_vector_kernel(
    const unsigned char* __restrict__ frontier_vec,
    const int* __restrict__ parent_actions,
    const int* __restrict__ d_env_cur_B,
    unsigned long long* __restrict__ out_sort_keys,
    int* __restrict__ out_cand_indices,
    int* __restrict__ d_solve_flags,
    DeviceWinnerState* __restrict__ d_winner,
    float* __restrict__ d_best_defects,
    const GpuControllerState* __restrict__ ctrl,
    SwarmDeviceParams params,
    int cur_B_bound,
    int depth
) {
    // 1 warp (32 lanes) per candidate; 8 warps per 256-thread block
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cand_idx = (blockIdx.x << 3) + warp_in_block;

    const int K = params.K;
    const int dim = params.dim;
    const int B = params.B;
    const int cands_per_env = cur_B_bound * K;
    const int total_cand = params.num_envs * cands_per_env;

    __shared__ unsigned char s_gens[MAX_GENS * MAX_D];
    __shared__ unsigned char s_target[MAX_D];
    __shared__ unsigned int s_counts[8][(MAX_D > 32) ? MAX_D : 1];

    // Stage generator vectors & target vector into shared memory once per block
    const int gen_bytes = K * dim;
    for (int i = threadIdx.x; i < gen_bytes; i += blockDim.x) {
        s_gens[i] = params.gen_vecs[i];
    }
    if (params.target_vec != nullptr) {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            s_target[i] = params.target_vec[i];
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            s_target[i] = (unsigned char)i;
        }
    }
    __syncthreads();

    if (cand_idx >= total_cand) return;

    const int env_id = cand_idx / cands_per_env;
    const int cand_in_env = cand_idx % cands_per_env;
    const int parent_idx = cand_in_env / K;
    const int gen_idx = cand_in_env % K;

    if (lane == 0) {
        out_cand_indices[cand_idx] = cand_in_env;
    }

    const int active_cur_B = d_env_cur_B[env_id];
    const int p_act = (parent_idx < active_cur_B) ? parent_actions[(size_t)env_id * (size_t)B + (size_t)parent_idx] : 0;

    bool valid = (parent_idx < active_cur_B) &&
                 (d_solve_flags[env_id] == 0) &&
                 !is_action_pruned(gen_idx, p_act, params);

    if (!valid) {
        if (lane == 0) {
            out_sort_keys[cand_idx] = PRUNED_KEY;
        }
        return;
    }

    const unsigned char* p_vec = frontier_vec + ((size_t)env_id * (size_t)B + (size_t)parent_idx) * (size_t)dim;
    const unsigned char* g_vec = s_gens + gen_idx * dim;

    float defect = 0.0f;
    uint64_t h_coord = 0ULL;

    if constexpr (MAX_D <= 32) {
        unsigned char cx = 0;
        if (lane < dim) {
            unsigned char px = p_vec[lane];
            cx = (px < dim) ? g_vec[px] : px;
            h_coord = splitmix64((((uint64_t)(lane + 1)) << 16) ^ (uint64_t)cx);
        }

        if constexpr (LOSS_MODE == LOSS_PAIRWISE_SYNCHRONIZING) {
            unsigned active_mask = (dim == 32) ? 0xFFFFFFFFu : ((1u << dim) - 1u);
            int mult = 0;
            if (lane < dim) {
                unsigned m = __match_any_sync(active_mask, (unsigned)cx);
                mult = __popc(m);
            }
            for (int off = 16; off > 0; off >>= 1) {
                mult += __shfl_xor_sync(0xFFFFFFFFu, mult, off);
            }
            float denom = (float)(dim * (dim - 1));
            if (denom < 1.0f) denom = 1.0f;
            defect = ((float)(dim * dim) - (float)mult) / denom;
        } else if constexpr (LOSS_MODE == LOSS_IMAGE_DEFECT) {
            unsigned active_mask = (dim == 32) ? 0xFFFFFFFFu : ((1u << dim) - 1u);
            int is_leader = 0;
            if (lane < dim) {
                unsigned m = __match_any_sync(active_mask, (unsigned)cx);
                is_leader = ((__ffs(m) - 1) == lane) ? 1 : 0;
            }
            int rank = __popc(__ballot_sync(0xFFFFFFFFu, is_leader));
            int denom = dim - params.target_rank;
            if (denom <= 0) denom = 1;
            defect = (float)(rank - params.target_rank) / (float)denom;
        } else if constexpr (LOSS_MODE == LOSS_DISCRETE_HAMMING) {
            int diff = (lane < dim && cx != s_target[lane]) ? 1 : 0;
            int diffs = __popc(__ballot_sync(0xFFFFFFFFu, diff));
            defect = (float)diffs / (float)dim;
        }
    } else {
        if constexpr (LOSS_MODE == LOSS_PAIRWISE_SYNCHRONIZING) {
            for (int r = lane; r < dim; r += 32) {
                s_counts[warp_in_block][r] = 0u;
            }
            __syncwarp();
            for (int x = lane; x < dim; x += 32) {
                unsigned char px = p_vec[x];
                unsigned char cx = (px < dim) ? g_vec[px] : px;
                h_coord ^= splitmix64((((uint64_t)(x + 1)) << 16) ^ (uint64_t)cx);
                if (cx < dim) {
                    atomicAdd(&s_counts[warp_in_block][cx], 1u);
                }
            }
            __syncwarp();
            unsigned int local_sq = 0u;
            for (int r = lane; r < dim; r += 32) {
                unsigned int cnt = s_counts[warp_in_block][r];
                local_sq += cnt * cnt;
            }
            for (int off = 16; off > 0; off >>= 1) {
                local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, off);
            }
            float denom = (float)(dim * (dim - 1));
            if (denom < 1.0f) denom = 1.0f;
            defect = ((float)(dim * dim) - (float)local_sq) / denom;
        } else if constexpr (LOSS_MODE == LOSS_IMAGE_DEFECT) {
            uint64_t mask0 = 0ULL, mask1 = 0ULL, mask2 = 0ULL, mask3 = 0ULL;
            for (int x = lane; x < dim; x += 32) {
                unsigned char px = p_vec[x];
                unsigned char cx = (px < dim) ? g_vec[px] : px;
                h_coord ^= splitmix64((((uint64_t)(x + 1)) << 16) ^ (uint64_t)cx);
                if (cx < 64) mask0 |= (1ULL << cx);
                else if (cx < 128) mask1 |= (1ULL << (cx - 64));
                else if (cx < 192) mask2 |= (1ULL << (cx - 128));
                else mask3 |= (1ULL << (cx - 192));
            }
            for (int off = 16; off > 0; off >>= 1) {
                mask0 |= __shfl_xor_sync(0xFFFFFFFFu, mask0, off);
                if constexpr (MAX_D > 64) {
                    mask1 |= __shfl_xor_sync(0xFFFFFFFFu, mask1, off);
                    mask2 |= __shfl_xor_sync(0xFFFFFFFFu, mask2, off);
                    mask3 |= __shfl_xor_sync(0xFFFFFFFFu, mask3, off);
                }
            }
            int rank = __popcll(mask0);
            if constexpr (MAX_D > 64) {
                rank += __popcll(mask1) + __popcll(mask2) + __popcll(mask3);
            }
            int denom = dim - params.target_rank;
            if (denom <= 0) denom = 1;
            defect = (float)(rank - params.target_rank) / (float)denom;
        } else {
            int local_diffs = 0;
            for (int x = lane; x < dim; x += 32) {
                unsigned char px = p_vec[x];
                unsigned char cx = (px < dim) ? g_vec[px] : px;
                h_coord ^= splitmix64((((uint64_t)(x + 1)) << 16) ^ (uint64_t)cx);
                if constexpr (LOSS_MODE == LOSS_DISCRETE_HAMMING) {
                    if (cx != s_target[x]) local_diffs++;
                }
            }
            if constexpr (LOSS_MODE == LOSS_DISCRETE_HAMMING) {
                for (int off = 16; off > 0; off >>= 1) {
                    local_diffs += __shfl_xor_sync(0xFFFFFFFFu, local_diffs, off);
                }
                defect = (float)local_diffs / (float)dim;
            }
        }
    }

    // Warp XOR-reduction of coordinate hash
    for (int off = 16; off > 0; off >>= 1) {
        h_coord ^= __shfl_xor_sync(0xFFFFFFFFu, h_coord, off);
    }

    if (lane == 0) {
        uint64_t h = splitmix64(h_coord ^ (uint64_t)dim);
        if (h == 0ULL) h = 1ULL;
        unsigned int epoch = ctrl[env_id].hash_epoch;
        if (!gpu_hash_insert(params.hash_table, params.env_hash_size, params.env_hash_mask, h, epoch, env_id)) {
            out_sort_keys[cand_idx] = PRUNED_KEY;
            return;
        }
        float d_clean = clamp_nonneg(defect);
        out_sort_keys[cand_idx] = pack_sort_key(d_clean, h, params.env_salts[env_id]);
        if (d_clean <= params.solve_threshold) {
            record_solution(d_clean, env_id, cand_in_env, depth, d_solve_flags, d_best_defects, d_winner);
        }
    }
}

// ---------------------------------------------------------------------------
// Path 2: Warp-Cooperative Matrix-Free Kernel for d=8 and d=16
// Uses 8 threads/matrix (d=8) or 16 threads/matrix (d=16), AoS [E][B][d][d].
// Evaluates M = G*A (and A' = M*G_inv if IS_CONJUGACY), plus B' if HAS_B,
// entirely in registers & warp shuffles with 0 spills and coalesced DRAM loads.
// ---------------------------------------------------------------------------
template <int DIM, bool IS_CONJUGACY, bool HAS_B, int LOSS_MODE>
__global__ void warp_matrix_eval_kernel(
    const float* __restrict__ frontier_a,
    const float* __restrict__ frontier_b,
    const int* __restrict__ parent_actions,
    const int* __restrict__ d_env_cur_B,
    unsigned long long* __restrict__ out_sort_keys,
    int* __restrict__ out_cand_indices,
    int* __restrict__ d_solve_flags,
    DeviceWinnerState* __restrict__ d_winner,
    float* __restrict__ d_best_defects,
    const GpuControllerState* __restrict__ ctrl,
    SwarmDeviceParams params,
    int cur_B_bound,
    int depth
) {
    constexpr int GROUP_SZ = DIM; // 8 or 16 threads per candidate
    const int lane = threadIdx.x & 31;
    const int r = lane & (GROUP_SZ - 1);
    const int group_base = lane & ~(GROUP_SZ - 1);

    const int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int cand_idx = global_tid / GROUP_SZ;

    const int K = params.K;
    const int B = params.B;
    const int cands_per_env = cur_B_bound * K;
    const int total_cand = params.num_envs * cands_per_env;

    // Stage generator matrices in shared memory if they fit (<= 32 KB)
    extern __shared__ float s_gens[];
    const bool use_smem_gens = (K * DIM * DIM * (int)sizeof(float)) <= 32768;
    if (use_smem_gens) {
        const int total_g_floats = K * DIM * DIM;
        for (int i = threadIdx.x; i < total_g_floats; i += blockDim.x) {
            s_gens[i] = params.stacked_gens[i];
        }
        __syncthreads();
    }

    int env_id = 0;
    int cand_in_env = 0;
    int parent_idx = 0;
    int gen_idx = 0;
    bool active = (cand_idx < total_cand);

    if (active) {
        env_id = cand_idx / cands_per_env;
        cand_in_env = cand_idx % cands_per_env;
        parent_idx = cand_in_env / K;
        gen_idx = cand_in_env % K;

        if (r == 0) {
            out_cand_indices[cand_idx] = cand_in_env;
        }

        int active_cur_B = d_env_cur_B[env_id];
        int p_act = (parent_idx < active_cur_B)
            ? parent_actions[(size_t)env_id * (size_t)B + (size_t)parent_idx]
            : 0;
        if (parent_idx >= active_cur_B ||
            d_solve_flags[env_id] != 0 ||
            is_action_pruned(gen_idx, p_act, params)) {
            active = false;
            if (r == 0) {
                out_sort_keys[cand_idx] = PRUNED_KEY;
            }
        }
    }

    // All lanes in warp must converge for __shfl_sync
    const float* gen_base = use_smem_gens ? s_gens : params.stacked_gens;
    const float* g_row_ptr = active ? (gen_base + (size_t)gen_idx * (DIM * DIM) + r * DIM) : nullptr;
    const float* g_inv_base = nullptr;
    if constexpr (IS_CONJUGACY) {
        if (active) {
            g_inv_base = (params.gen_invs == nullptr && use_smem_gens)
                ? (s_gens + (size_t)params.inv_table[gen_idx] * (DIM * DIM))
                : get_inv_gen_ptr(gen_idx, params.stacked_gens, params.gen_invs, params.inv_table, DIM);
        }
    }

    float norm_sq_a = 0.0f;
    float diag_sq_a = 0.0f;
    float tr_a = 0.0f;
    float tril_norm_a = 0.0f;
    float diff_target_sq = 0.0f;
    float sum_v_sq = 0.0f;
    float norm_sq_b = 0.0f;
    float diag_sq_b = 0.0f;
    float tril_norm_b = 0.0f;
    float proj_dots[HASH_M];
    #pragma unroll
    for (int m = 0; m < HASH_M; m++) proj_dots[m] = 0.0f;

    constexpr int NUM_MATS = HAS_B ? 2 : 1;
    #pragma unroll 1
    for (int mat_idx = 0; mat_idx < NUM_MATS; mat_idx++) {
        float a_row[DIM];
        float m_row[DIM];
        if (active) {
            const float* base_front = (mat_idx == 0) ? frontier_a : frontier_b;
            const float* src = base_front + ((size_t)env_id * (size_t)B + (size_t)parent_idx) * (DIM * DIM) + r * DIM;
            const float4* s4 = (const float4*)src;
            #pragma unroll
            for (int v = 0; v < DIM / 4; v++) {
                float4 f = s4[v];
                a_row[v * 4 + 0] = f.x;
                a_row[v * 4 + 1] = f.y;
                a_row[v * 4 + 2] = f.z;
                a_row[v * 4 + 3] = f.w;
            }
        } else {
            #pragma unroll
            for (int c = 0; c < DIM; c++) a_row[c] = 0.0f;
        }

        // M = G * X
        #pragma unroll
        for (int c = 0; c < DIM; c++) m_row[c] = 0.0f;

        #pragma unroll
        for (int k = 0; k < DIM; k++) {
            float gk = active ? g_row_ptr[k] : 0.0f;
            #pragma unroll
            for (int c = 0; c < DIM; c++) {
                float akc = __shfl_sync(0xFFFFFFFFu, a_row[c], group_base + k);
                m_row[c] += gk * akc;
            }
        }

        // Reuse a_row to store X' = M * G_inv (or M if LEFT_MULT)
        if constexpr (IS_CONJUGACY) {
            #pragma unroll
            for (int c = 0; c < DIM; c++) a_row[c] = 0.0f;
            if (active) {
                #pragma unroll
                for (int k = 0; k < DIM; k++) {
                    float mk = m_row[k];
                    const float4* gi4 = (const float4*)(g_inv_base + k * DIM);
                    #pragma unroll
                    for (int v = 0; v < DIM / 4; v++) {
                        float4 f = gi4[v];
                        a_row[v * 4 + 0] += mk * f.x;
                        a_row[v * 4 + 1] += mk * f.y;
                        a_row[v * 4 + 2] += mk * f.z;
                        a_row[v * 4 + 3] += mk * f.w;
                    }
                }
            }
        } else {
            #pragma unroll
            for (int c = 0; c < DIM; c++) a_row[c] = m_row[c];
        }

        if (mat_idx == 0) {
            if (active) {
                float v_r = 0.0f;
                #pragma unroll
                for (int c = 0; c < DIM; c++) {
                    float val = a_row[c];
                    norm_sq_a += val * val;
                    if constexpr (LOSS_MODE == LOSS_PAIRWISE_SYNCHRONIZING) {
                        v_r += val;
                    }
                    if (r == c) {
                        tr_a += val;
                        diag_sq_a += val * val;
                    }
                    if constexpr (LOSS_MODE == LOSS_LIE_SOLVABILITY) {
                        if (r > c) tril_norm_a += val * val;
                    } else if constexpr (LOSS_MODE == LOSS_TARGET_MATRIX || LOSS_MODE == LOSS_INVARIANT_SUBSPACE) {
                        float diff = val - params.target_mask[r * DIM + c];
                        diff_target_sq += diff * diff;
                    }
                }
                if constexpr (LOSS_MODE == LOSS_PAIRWISE_SYNCHRONIZING) {
                    sum_v_sq = v_r * v_r;
                }
            }

            if constexpr (LOSS_MODE == LOSS_SUBSPACE_CONTAINMENT) {
                #pragma unroll
                for (int c = 0; c < DIM; c++) m_row[c] = 0.0f;
                #pragma unroll
                for (int k = 0; k < DIM; k++) {
                    float pik = active ? params.target_mask[r * DIM + k] : 0.0f;
                    #pragma unroll
                    for (int c = 0; c < DIM; c++) {
                        float akc = __shfl_sync(0xFFFFFFFFu, a_row[c], group_base + k);
                        m_row[c] += pik * akc;
                    }
                }
                if (active) {
                    #pragma unroll
                    for (int c = 0; c < DIM; c++) {
                        float diff = a_row[c] - m_row[c];
                        diff_target_sq += diff * diff;
                    }
                }
            }
        } else {
            if (active) {
                #pragma unroll
                for (int c = 0; c < DIM; c++) {
                    float val = a_row[c];
                    norm_sq_b += val * val;
                    if (r == c) diag_sq_b += val * val;
                    if constexpr (LOSS_MODE == LOSS_LIE_SOLVABILITY) {
                        if (r > c) tril_norm_b += val * val;
                    }
                }
            }
        }

        if (active) {
            const float proj_weight = (mat_idx == 0) ? 1.0f : 0.314159f;
            #pragma unroll
            for (int m = 0; m < HASH_M; m++) {
                const float4* p4 = (const float4*)(params.proj + (size_t)m * (DIM * DIM) + r * DIM);
                float d_m = 0.0f;
                #pragma unroll
                for (int v = 0; v < DIM / 4; v++) {
                    float4 pf = p4[v];
                    d_m += pf.x * a_row[v * 4 + 0] +
                           pf.y * a_row[v * 4 + 1] +
                           pf.z * a_row[v * 4 + 2] +
                           pf.w * a_row[v * 4 + 3];
                }
                proj_dots[m] += proj_weight * d_m;
            }
        }
    }

    // Group shuffle reduction across GROUP_SZ threads (offsets 8,4,2,1 for d=16; 4,2,1 for d=8)
    #pragma unroll
    for (int off = GROUP_SZ / 2; off > 0; off >>= 1) {
        norm_sq_a += __shfl_xor_sync(0xFFFFFFFFu, norm_sq_a, off);
        if constexpr (LOSS_MODE == LOSS_SYMPLECTIC_IDENTITY) {
            tr_a += __shfl_xor_sync(0xFFFFFFFFu, tr_a, off);
        }
        if constexpr (LOSS_MODE == LOSS_SPECTRAL_DIAGONAL) {
            diag_sq_a += __shfl_xor_sync(0xFFFFFFFFu, diag_sq_a, off);
        }
        if constexpr (LOSS_MODE == LOSS_LIE_SOLVABILITY) {
            tril_norm_a += __shfl_xor_sync(0xFFFFFFFFu, tril_norm_a, off);
        }
        if constexpr (LOSS_MODE == LOSS_TARGET_MATRIX || LOSS_MODE == LOSS_SUBSPACE_CONTAINMENT || LOSS_MODE == LOSS_INVARIANT_SUBSPACE) {
            diff_target_sq += __shfl_xor_sync(0xFFFFFFFFu, diff_target_sq, off);
        }
        if constexpr (LOSS_MODE == LOSS_PAIRWISE_SYNCHRONIZING) {
            sum_v_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_v_sq, off);
        }
        if constexpr (HAS_B) {
            norm_sq_b += __shfl_xor_sync(0xFFFFFFFFu, norm_sq_b, off);
            if constexpr (LOSS_MODE == LOSS_SPECTRAL_DIAGONAL) {
                diag_sq_b += __shfl_xor_sync(0xFFFFFFFFu, diag_sq_b, off);
            }
            if constexpr (LOSS_MODE == LOSS_LIE_SOLVABILITY) {
                tril_norm_b += __shfl_xor_sync(0xFFFFFFFFu, tril_norm_b, off);
            }
        }
        #pragma unroll
        for (int m = 0; m < HASH_M; m++) {
            proj_dots[m] += __shfl_xor_sync(0xFFFFFFFFu, proj_dots[m], off);
        }
    }

    if (!active || r != 0) return;

    float ref_norm = (params.base_norm > 1e-4f) ? params.base_norm : (float)DIM;
    bool diverge = (norm_sq_a > 100.0f * ref_norm) || !isfinite(norm_sq_a);
    if constexpr (IS_CONJUGACY) {
        if (norm_sq_a < 1e-4f) diverge = true;
    }
    if constexpr (HAS_B) {
        if (norm_sq_b > 100.0f * ref_norm || !isfinite(norm_sq_b)) diverge = true;
    }
    if (diverge) {
        out_sort_keys[cand_idx] = PRUNED_KEY;
        return;
    }

    float defect = 0.0f;
    if constexpr (LOSS_MODE == LOSS_SYMPLECTIC_IDENTITY) {
        defect = (norm_sq_a + (float)DIM - 2.0f * tr_a) / (float)DIM;
    } else if constexpr (LOSS_MODE == LOSS_LIE_SOLVABILITY) {
        defect = (tril_norm_a + tril_norm_b) / ref_norm;
    } else if constexpr (LOSS_MODE == LOSS_SPECTRAL_DIAGONAL) {
        float off_a = norm_sq_a - diag_sq_a;
        if (off_a < 0.0f) off_a = 0.0f;
        float off_b = norm_sq_b - diag_sq_b;
        if (off_b < 0.0f) off_b = 0.0f;
        defect = (off_a + off_b) / ref_norm;
    } else if constexpr (LOSS_MODE == LOSS_TARGET_MATRIX) {
        defect = diff_target_sq / ref_norm;
    } else if constexpr (LOSS_MODE == LOSS_PAIRWISE_SYNCHRONIZING) {
        float denom = (float)(DIM * (DIM - 1));
        defect = ((float)(DIM * DIM) - sum_v_sq) / denom;
    } else {
        defect = diff_target_sq / (float)DIM;
    }
    defect = clamp_nonneg(defect);

    uint64_t h = 0ULL;
    #pragma unroll
    for (int m = 0; m < HASH_M; m++) {
        long long z = llroundf(proj_dots[m] / params.hash_delta);
        h += (uint64_t)z * proj_multiplier(m);
    }
    h = splitmix64(h);
    if (h == 0ULL) h = 1ULL;

    unsigned int epoch = ctrl[env_id].hash_epoch;
    if (!gpu_hash_insert(params.hash_table, params.env_hash_size, params.env_hash_mask, h, epoch, env_id)) {
        out_sort_keys[cand_idx] = PRUNED_KEY;
        return;
    }

    out_sort_keys[cand_idx] = pack_sort_key(defect, h, params.env_salts[env_id]);
    if (defect <= params.solve_threshold) {
        record_solution(defect, env_id, cand_in_env, depth, d_solve_flags, d_best_defects, d_winner);
    }
}

// ---------------------------------------------------------------------------
// Path 3: General Dense Matrix Evaluation Kernel (arbitrary d <= 64, e.g. d=64)
// Reads cuBLAS AoS output [E][cur_B_bound][K][d][d] or per-env [K][cur_B][d][d]
// ---------------------------------------------------------------------------
__global__ void general_matrix_eval_kernel(
    const float* __restrict__ gemm_out_a,
    const float* __restrict__ gemm_out_b,
    const int* __restrict__ parent_actions,
    const int* __restrict__ d_env_cur_B,
    unsigned long long* __restrict__ out_sort_keys,
    int* __restrict__ out_cand_indices,
    int* __restrict__ d_solve_flags,
    DeviceWinnerState* __restrict__ d_winner,
    float* __restrict__ d_best_defects,
    const GpuControllerState* __restrict__ ctrl,
    SwarmDeviceParams params,
    int cur_B_bound,
    int depth
) {
    // 1 warp (32 lanes) per candidate matrix
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cand_idx = (blockIdx.x << 3) + warp_in_block;

    const int K = params.K;
    const int dim = params.dim;
    const int B = params.B;
    const int cands_per_env = cur_B_bound * K;
    const int total_cand = params.num_envs * cands_per_env;
    if (cand_idx >= total_cand) return;

    const int env_id = cand_idx / cands_per_env;
    const int cand_in_env = cand_idx % cands_per_env;
    const int parent_idx = cand_in_env / K;
    const int gen_idx = cand_in_env % K;

    if (lane == 0) {
        out_cand_indices[cand_idx] = cand_in_env;
    }

    const int active_cur_B = d_env_cur_B[env_id];
    const int p_act = (parent_idx < active_cur_B)
        ? parent_actions[(size_t)env_id * (size_t)B + (size_t)parent_idx]
        : 0;

    if (parent_idx >= active_cur_B ||
        d_solve_flags[env_id] != 0 ||
        is_action_pruned(gen_idx, p_act, params)) {
        if (lane == 0) {
            out_sort_keys[cand_idx] = PRUNED_KEY;
        }
        return;
    }

    // Layout of gemm_out_a: [E][K][cur_B_bound][dim][dim] (row-major per matrix)
    const size_t mat_elems = (size_t)dim * (size_t)dim;
    const size_t mat_offset = (((size_t)env_id * (size_t)K + (size_t)gen_idx) * (size_t)cur_B_bound + (size_t)parent_idx) * mat_elems;
    const float* mat_a = gemm_out_a + mat_offset;
    const float* mat_b = (params.has_b && gemm_out_b) ? (gemm_out_b + mat_offset) : nullptr;

    float norm_sq_a = 0.0f;
    float diag_sq_a = 0.0f;
    float tr_a = 0.0f;
    float tril_norm_a = 0.0f;
    float diff_target_sq = 0.0f;
    float sum_v_sq = 0.0f;

    float norm_sq_b = 0.0f;
    float diag_sq_b = 0.0f;
    float tril_norm_b = 0.0f;

    float proj_dots[HASH_M];
    #pragma unroll
    for (int m = 0; m < HASH_M; m++) proj_dots[m] = 0.0f;

    if (params.loss_mode == LOSS_PAIRWISE_SYNCHRONIZING) {
        // Row-wise parallel across 32 lanes
        for (int r = lane; r < dim; r += 32) {
            float v_r = 0.0f;
            const float* row = mat_a + (size_t)r * (size_t)dim;
            for (int c = 0; c < dim; c++) {
                float val = row[c];
                norm_sq_a += val * val;
                v_r += val;
            }
            sum_v_sq += v_r * v_r;
        }
    } else if (params.loss_mode == LOSS_SUBSPACE_CONTAINMENT) {
        // Each lane computes entries for rows r = lane, lane + 32, ...
        for (int r = lane; r < dim; r += 32) {
            const float* pi_row = params.target_mask + (size_t)r * (size_t)dim;
            const float* a_row = mat_a + (size_t)r * (size_t)dim;
            for (int c = 0; c < dim; c++) {
                float val = a_row[c];
                norm_sq_a += val * val;
                float pi_a = 0.0f;
                for (int k = 0; k < dim; k++) {
                    pi_a += pi_row[k] * mat_a[(size_t)k * (size_t)dim + (size_t)c];
                }
                float diff = val - pi_a;
                diff_target_sq += diff * diff;
            }
        }
    } else {
        for (size_t idx = (size_t)lane; idx < mat_elems; idx += 32) {
            int r = (int)(idx / (size_t)dim);
            int c = (int)(idx % (size_t)dim);
            float val = mat_a[idx];
            norm_sq_a += val * val;
            if (r == c) {
                tr_a += val;
                diag_sq_a += val * val;
            }
            if (params.loss_mode == LOSS_LIE_SOLVABILITY) {
                if (r > c) tril_norm_a += val * val;
            } else if (params.loss_mode == LOSS_TARGET_MATRIX || params.loss_mode == LOSS_INVARIANT_SUBSPACE) {
                float diff = val - params.target_mask[idx];
                diff_target_sq += diff * diff;
            }
        }
    }

    for (size_t idx = (size_t)lane; idx < mat_elems; idx += 32) {
        float val = mat_a[idx];
        #pragma unroll 4
        for (int m = 0; m < HASH_M; m++) {
            proj_dots[m] += val * params.proj[(size_t)m * mat_elems + idx];
        }
    }

    if (mat_b != nullptr) {
        for (size_t idx = (size_t)lane; idx < mat_elems; idx += 32) {
            int r = (int)(idx / (size_t)dim);
            int c = (int)(idx % (size_t)dim);
            float val = mat_b[idx];
            norm_sq_b += val * val;
            if (r == c) diag_sq_b += val * val;
            if (params.loss_mode == LOSS_LIE_SOLVABILITY && r > c) {
                tril_norm_b += val * val;
            }
            #pragma unroll 4
            for (int m = 0; m < HASH_M; m++) {
                proj_dots[m] += 0.314159f * val * params.proj[(size_t)m * mat_elems + idx];
            }
        }
    }

    // Warp reduction
    for (int off = 16; off > 0; off >>= 1) {
        norm_sq_a += __shfl_xor_sync(0xFFFFFFFFu, norm_sq_a, off);
        diag_sq_a += __shfl_xor_sync(0xFFFFFFFFu, diag_sq_a, off);
        tr_a += __shfl_xor_sync(0xFFFFFFFFu, tr_a, off);
        tril_norm_a += __shfl_xor_sync(0xFFFFFFFFu, tril_norm_a, off);
        diff_target_sq += __shfl_xor_sync(0xFFFFFFFFu, diff_target_sq, off);
        sum_v_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_v_sq, off);
        norm_sq_b += __shfl_xor_sync(0xFFFFFFFFu, norm_sq_b, off);
        diag_sq_b += __shfl_xor_sync(0xFFFFFFFFu, diag_sq_b, off);
        tril_norm_b += __shfl_xor_sync(0xFFFFFFFFu, tril_norm_b, off);
        #pragma unroll
        for (int m = 0; m < HASH_M; m++) {
            proj_dots[m] += __shfl_xor_sync(0xFFFFFFFFu, proj_dots[m], off);
        }
    }

    if (lane != 0) return;

    float ref_norm = (params.base_norm > 1e-4f) ? params.base_norm : (float)dim;
    bool diverge = (norm_sq_a > 100.0f * ref_norm) || !isfinite(norm_sq_a);
    if (params.transform_type == TRANSFORM_CONJUGACY_PAIR && norm_sq_a < 1e-4f) {
        diverge = true;
    }
    if (mat_b != nullptr && (norm_sq_b > 100.0f * ref_norm || !isfinite(norm_sq_b))) {
        diverge = true;
    }
    if (diverge) {
        out_sort_keys[cand_idx] = PRUNED_KEY;
        return;
    }

    float defect = 0.0f;
    if (params.loss_mode == LOSS_SYMPLECTIC_IDENTITY) {
        defect = (norm_sq_a + (float)dim - 2.0f * tr_a) / (float)dim;
    } else if (params.loss_mode == LOSS_LIE_SOLVABILITY) {
        defect = (tril_norm_a + tril_norm_b) / ref_norm;
    } else if (params.loss_mode == LOSS_SPECTRAL_DIAGONAL) {
        float off_a = clamp_nonneg(norm_sq_a - diag_sq_a);
        float off_b = clamp_nonneg(norm_sq_b - diag_sq_b);
        defect = (off_a + off_b) / ref_norm;
    } else if (params.loss_mode == LOSS_TARGET_MATRIX) {
        defect = diff_target_sq / ref_norm;
    } else if (params.loss_mode == LOSS_PAIRWISE_SYNCHRONIZING) {
        float denom = (float)(dim * (dim - 1));
        if (denom < 1.0f) denom = 1.0f;
        defect = ((float)(dim * dim) - sum_v_sq) / denom;
    } else {
        defect = diff_target_sq / (float)dim;
    }
    defect = clamp_nonneg(defect);

    uint64_t h = 0ULL;
    #pragma unroll
    for (int m = 0; m < HASH_M; m++) {
        long long z = llroundf(proj_dots[m] / params.hash_delta);
        h += (uint64_t)z * proj_multiplier(m);
    }
    h = splitmix64(h);
    if (h == 0ULL) h = 1ULL;

    unsigned int epoch = ctrl[env_id].hash_epoch;
    if (!gpu_hash_insert(params.hash_table, params.env_hash_size, params.env_hash_mask, h, epoch, env_id)) {
        out_sort_keys[cand_idx] = PRUNED_KEY;
        return;
    }

    out_sort_keys[cand_idx] = pack_sort_key(defect, h, params.env_salts[env_id]);
    if (defect <= params.solve_threshold) {
        record_solution(defect, env_id, cand_in_env, depth, d_solve_flags, d_best_defects, d_winner);
    }
}

// ---------------------------------------------------------------------------
// Segment Offsets Kernel (GPU-computed when E > 16; eliminates host ring race)
// ---------------------------------------------------------------------------
__global__ void set_segment_offsets_kernel(int* __restrict__ offsets, int E, int cands_per_env) {
    for (int e = threadIdx.x; e <= E; e += blockDim.x) {
        offsets[e] = e * cands_per_env;
    }
}

// ---------------------------------------------------------------------------
// Fused Dynamic Beam Variance & On-Chip Search Controller Kernel
// ---------------------------------------------------------------------------
__global__ void fused_variance_controller_kernel(
    const unsigned long long* __restrict__ sorted_sort_keys,
    int next_B,
    int cands_per_env,
    int depth,
    int archive_capacity,
    int* __restrict__ d_archive_count,
    const int* __restrict__ d_solve_flags,
    float* __restrict__ d_best_defects,
    int* __restrict__ d_env_next_B,
    DeviceWinnerState* __restrict__ d_winner,
    GpuControllerState* __restrict__ ctrl,
    int num_envs,
    float base_archive_ratio,
    int base_stagnation_limit
) {
    int env_id = blockIdx.x;
    if (env_id >= num_envs) return;

    GpuControllerState* env_ctrl = ctrl + env_id;
    if (d_solve_flags != nullptr && d_solve_flags[env_id] != 0) {
        if (threadIdx.x == 0) {
            d_env_next_B[env_id] = 0;
        }
        return;
    }

    __shared__ float s_sum[256];
    __shared__ float s_sum_sq[256];
    __shared__ int s_count[256];
    __shared__ float s_max[256];

    const unsigned long long* env_keys = sorted_sort_keys + (size_t)env_id * (size_t)cands_per_env;
    float min_d = __uint_as_float((unsigned int)(env_keys[0] >> 32));
    bool has_valid_0 = isfinite(min_d) && (min_d < 1e8f);
    float shift_d = has_valid_0 ? min_d : 0.0f;

    int tid = threadIdx.x;
    float local_sum = 0.0f;
    float local_sum_sq = 0.0f;
    int local_count = 0;
    float local_max = 0.0f;

    for (int i = tid; i < next_B; i += blockDim.x) {
        float d = __uint_as_float((unsigned int)(env_keys[i] >> 32));
        if (isfinite(d) && d < 1e8f) {
            float delta = d - shift_d;
            local_sum += delta;
            local_sum_sq += delta * delta;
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
        float mean_shifted = s_sum[0] / n;
        float var = (s_sum_sq[0] / n) - (mean_shifted * mean_shifted);
        if (var < 0.0f) var = 0.0f;

        float best_now = (valid_n > 0) ? min_d : 1e9f;
        float max_d = (valid_n > 0) ? s_max[0] : 0.0f;

        if (best_now < env_ctrl->best_defect) {
            env_ctrl->best_defect = best_now;
        }
        if (d_best_defects) {
            d_best_defects[env_id] = env_ctrl->best_defect;
        }

        // Velocity, stagnation & on-GPU epoch-tagged stratum flush
        if (depth == 0) {
            env_ctrl->prev_best = best_now;
            env_ctrl->stagnation_count = 0;
            env_ctrl->stratum_transition = 0;
        } else if (valid_n > 0) {
            float delta_best = env_ctrl->prev_best - best_now;
            if (delta_best > 1e-4f) {
                env_ctrl->stratum_transition = 1;
                env_ctrl->stratum_flushes++;
                env_ctrl->hash_epoch = (env_ctrl->hash_epoch >= 65534u) ? 1u : (env_ctrl->hash_epoch + 1u);
                d_archive_count[env_id] = 0;
                env_ctrl->stagnation_count = 0;
                env_ctrl->prev_best = best_now;
            } else if (delta_best < 1e-5f) {
                env_ctrl->stagnation_count++;
                env_ctrl->stratum_transition = 0;
            } else {
                env_ctrl->stagnation_count = 0;
                env_ctrl->prev_best = best_now;
                env_ctrl->stratum_transition = 0;
            }
        } else {
            env_ctrl->stagnation_count++;
            env_ctrl->stratum_transition = 0;
        }

        // Per-environment exploration portfolio parameters
        float env_arch_ratio = (base_archive_ratio > 0.0f) ? base_archive_ratio : 0.20f;
        int env_stag_limit = (base_stagnation_limit > 0) ? base_stagnation_limit : 3;
        if (num_envs > 1 && env_id > 0) {
            static constexpr float kRatios[4] = {0.10f, 0.20f, 0.35f, 0.50f};
            static constexpr int kStags[4] = {2, 3, 4, 5};
            env_arch_ratio = kRatios[(env_id - 1) & 3];
            env_stag_limit = kStags[((env_id - 1) >> 2) & 3];
        }

        bool is_plateau = ((var < 0.02f) || (max_d - best_now < 0.2f)) && (env_ctrl->stagnation_count >= 2);
        if (is_plateau) {
            env_ctrl->plateau_mode = 1;
            env_ctrl->plateau_steps++;
            if (var < env_ctrl->min_var) env_ctrl->min_var = var;
            if (env_ctrl->plateau_steps >= 4 && env_ctrl->horizon_extended == 0) {
                env_ctrl->horizon_extended = 1;
                atomicExch(&d_winner->any_horizon_extended, 1);
            }
        } else {
            env_ctrl->plateau_mode = 0;
        }
        env_ctrl->beam_var = var;

        // Snapshot archive count AFTER potential stratum reset
        int total_arch = d_archive_count[env_id];
        if (total_arch > archive_capacity) total_arch = archive_capacity;
        env_ctrl->arch_count_snapshot = total_arch;

        int inject_count = 0;
        if (valid_n == 0 && total_arch > 0) {
            inject_count = (next_B < total_arch) ? next_B : total_arch;
        } else if (env_ctrl->stagnation_count >= env_stag_limit && total_arch > 1) {
            float alpha_reseed = is_plateau ? fminf(0.60f, env_arch_ratio * 1.5f) : env_arch_ratio;
            inject_count = (int)(next_B * alpha_reseed);
            if (inject_count < 1) inject_count = 1;
            if (inject_count > total_arch) inject_count = total_arch;
            if (inject_count > next_B / 3) inject_count = next_B / 3;
        }

        int normal_cap = next_B - inject_count;
        int active_normal = (valid_n < normal_cap) ? valid_n : normal_cap;
        if (active_normal < 0) active_normal = 0;

        env_ctrl->active_normal_count = active_normal;
        env_ctrl->reseed_count = inject_count;
        env_ctrl->total_reseeds += inject_count;
        d_env_next_B[env_id] = active_normal + inject_count;
    }
}

// ---------------------------------------------------------------------------
// Gather + Recompute Kernels (Zero Intermediate Candidate Matrices/Vectors)
// Writes directly to d_parent_tape and d_action_tape for current depth.
// Reads ONLY from arch_count_snapshot; milestone archival runs in separate kernel.
// ---------------------------------------------------------------------------
__global__ void gather_reseed_vector_kernel(
    const unsigned char* __restrict__ cur_frontier_vec,
    const unsigned long long* __restrict__ sorted_sort_keys,
    const int* __restrict__ sorted_cand_idx,
    unsigned char* __restrict__ next_frontier_vec,
    int* __restrict__ next_actions,
    int* __restrict__ tape_parents,
    int* __restrict__ tape_actions,
    int* __restrict__ tape_jump_depth,
    const unsigned char* __restrict__ archive_vec,
    const int* __restrict__ archive_depth,
    const int* __restrict__ archive_action,
    const int* __restrict__ archive_parent_idx,
    const int* __restrict__ d_solve_flags,
    const GpuControllerState* __restrict__ ctrl,
    SwarmDeviceParams params,
    int cands_per_env,
    int next_B
) {
    const int env_id = blockIdx.x;
    if (d_solve_flags[env_id] != 0) return;

    const GpuControllerState env_ctrl = ctrl[env_id];
    const int active_normal = env_ctrl.active_normal_count;
    const int reseed_count = env_ctrl.reseed_count;
    const int total_out = active_normal + reseed_count;

    // 1 warp per surviving frontier slot
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int new_b = (blockIdx.y << 3) + warp_in_block;
    if (new_b >= total_out || new_b >= next_B) return;

    const int dim = params.dim;
    const int K = params.K;
    const int B = params.B;
    const size_t env_next_offset = (size_t)env_id * (size_t)B + (size_t)new_b;
    unsigned char* dst_v = next_frontier_vec + env_next_offset * (size_t)dim;

    if (new_b < active_normal) {
        const size_t sorted_pos = (size_t)env_id * (size_t)cands_per_env + (size_t)new_b;
        const int cand_in_env = sorted_cand_idx[sorted_pos];
        const int parent_idx = cand_in_env / K;
        const int gen_idx = cand_in_env % K;

        if (lane == 0) {
            next_actions[env_next_offset] = gen_idx;
            tape_parents[env_next_offset] = parent_idx;
            tape_actions[env_next_offset] = gen_idx;
            tape_jump_depth[env_next_offset] = -1;
        }

        const unsigned char* p_vec = cur_frontier_vec + ((size_t)env_id * (size_t)B + (size_t)parent_idx) * (size_t)dim;
        const unsigned char* g_vec = params.gen_vecs + (size_t)gen_idx * (size_t)dim;
        for (int x = lane; x < dim; x += 32) {
            unsigned char px = p_vec[x];
            dst_v[x] = (px < dim) ? g_vec[px] : px;
        }
    } else {
        const int inj_i = new_b - active_normal;
        int arch_env = env_id;
        int arch_snap = env_ctrl.arch_count_snapshot;

        // Cross-island pollination when deeply stagnated
        if (params.num_envs > 1 && env_ctrl.stagnation_count >= 4 && (inj_i % 3 == 0)) {
            int sibling = (env_id + 1) % params.num_envs;
            int sib_snap = ctrl[sibling].arch_count_snapshot;
            if (sib_snap > 0) {
                arch_env = sibling;
                arch_snap = sib_snap;
            }
        }
        if (arch_snap <= 0) return;

        const int arch_slot = (int)(((size_t)inj_i * 37ULL + (size_t)env_id * 101ULL) % (size_t)arch_snap) % params.archive_capacity;
        const size_t global_arch_slot = (size_t)arch_env * (size_t)params.archive_capacity + (size_t)arch_slot;

        if (lane == 0) {
            int a_act = archive_action[global_arch_slot];
            int a_par = archive_parent_idx[global_arch_slot];
            int a_dep = archive_depth[global_arch_slot];
            next_actions[env_next_offset] = a_act;
            tape_parents[env_next_offset] = a_par;
            tape_actions[env_next_offset] = a_act;
            tape_jump_depth[env_next_offset] = (arch_env << 16) | (a_dep & 0xFFFF);
        }

        const unsigned char* arch_v = archive_vec + global_arch_slot * (size_t)dim;
        for (int x = lane; x < dim; x += 32) {
            dst_v[x] = arch_v[x];
        }
    }
}

template <int DIM, bool IS_CONJUGACY, bool HAS_B>
__global__ void gather_reseed_small_matrix_kernel(
    const float* __restrict__ cur_frontier_a,
    const float* __restrict__ cur_frontier_b,
    const int* __restrict__ sorted_cand_idx,
    float* __restrict__ next_frontier_a,
    float* __restrict__ next_frontier_b,
    int* __restrict__ next_actions,
    int* __restrict__ tape_parents,
    int* __restrict__ tape_actions,
    int* __restrict__ tape_jump_depth,
    const float* __restrict__ archive_a,
    const float* __restrict__ archive_b,
    const int* __restrict__ archive_depth,
    const int* __restrict__ archive_action,
    const int* __restrict__ archive_parent_idx,
    const int* __restrict__ d_solve_flags,
    const GpuControllerState* __restrict__ ctrl,
    SwarmDeviceParams params,
    int cands_per_env,
    int next_B
) {
    const int env_id = blockIdx.x;
    if (d_solve_flags[env_id] != 0) return;

    const GpuControllerState env_ctrl = ctrl[env_id];
    const int active_normal = env_ctrl.active_normal_count;
    const int reseed_count = env_ctrl.reseed_count;
    const int total_out = active_normal + reseed_count;

    constexpr int GROUP_SZ = DIM; // 8 or 16 threads per surviving matrix
    const int lane = threadIdx.x & 31;
    const int r = lane & (GROUP_SZ - 1);
    const int group_base = lane & ~(GROUP_SZ - 1);
    const int new_b = (blockIdx.y * blockDim.x + threadIdx.x) / GROUP_SZ;

    bool active = (new_b < total_out) && (new_b < next_B);

    const int K = params.K;
    const int B = params.B;
    const size_t mat_elems = (size_t)DIM * (size_t)DIM;
    const size_t env_next_offset = (size_t)env_id * (size_t)B + (size_t)new_b;

    bool is_normal = active && (new_b < active_normal);
    int parent_idx = 0;
    int gen_idx = 0;
    if (is_normal) {
        const int cand_in_env = sorted_cand_idx[(size_t)env_id * (size_t)cands_per_env + (size_t)new_b];
        parent_idx = cand_in_env / K;
        gen_idx = cand_in_env % K;
        if (r == 0) {
            next_actions[env_next_offset] = gen_idx;
            tape_parents[env_next_offset] = parent_idx;
            tape_actions[env_next_offset] = gen_idx;
            tape_jump_depth[env_next_offset] = -1;
        }
    }

    const float* g_row = is_normal ? (params.stacked_gens + (size_t)gen_idx * mat_elems + r * DIM) : nullptr;
    const float* g_inv_base = nullptr;
    if constexpr (IS_CONJUGACY) {
        if (is_normal) {
            g_inv_base = get_inv_gen_ptr(gen_idx, params.stacked_gens, params.gen_invs, params.inv_table, DIM);
        }
    }

    constexpr int NUM_MATS = HAS_B ? 2 : 1;
    #pragma unroll 1
    for (int mat_idx = 0; mat_idx < NUM_MATS; mat_idx++) {
        float a_row[DIM];
        float m_row[DIM];
        if (is_normal) {
            const float* src_front = (mat_idx == 0) ? cur_frontier_a : cur_frontier_b;
            const float4* s4 = (const float4*)(src_front + ((size_t)env_id * (size_t)B + (size_t)parent_idx) * mat_elems + r * DIM);
            #pragma unroll
            for (int v = 0; v < DIM / 4; v++) {
                float4 f = s4[v];
                a_row[v * 4 + 0] = f.x; a_row[v * 4 + 1] = f.y; a_row[v * 4 + 2] = f.z; a_row[v * 4 + 3] = f.w;
            }
        } else {
            #pragma unroll
            for (int c = 0; c < DIM; c++) a_row[c] = 0.0f;
        }

        #pragma unroll
        for (int c = 0; c < DIM; c++) m_row[c] = 0.0f;
        #pragma unroll
        for (int k = 0; k < DIM; k++) {
            float gk = is_normal ? g_row[k] : 0.0f;
            #pragma unroll
            for (int c = 0; c < DIM; c++) {
                float akc = __shfl_sync(0xFFFFFFFFu, a_row[c], group_base + k);
                m_row[c] += gk * akc;
            }
        }

        if (is_normal) {
            if constexpr (IS_CONJUGACY) {
                #pragma unroll
                for (int c = 0; c < DIM; c++) a_row[c] = 0.0f;
                #pragma unroll
                for (int k = 0; k < DIM; k++) {
                    float mk = m_row[k];
                    const float4* gi4 = (const float4*)(g_inv_base + k * DIM);
                    #pragma unroll
                    for (int v = 0; v < DIM / 4; v++) {
                        float4 f = gi4[v];
                        a_row[v * 4 + 0] += mk * f.x; a_row[v * 4 + 1] += mk * f.y;
                        a_row[v * 4 + 2] += mk * f.z; a_row[v * 4 + 3] += mk * f.w;
                    }
                }
            } else {
                #pragma unroll
                for (int c = 0; c < DIM; c++) a_row[c] = m_row[c];
            }
            float* dst_front = (mat_idx == 0) ? next_frontier_a : next_frontier_b;
            float4* dst4 = (float4*)(dst_front + env_next_offset * mat_elems + r * DIM);
            #pragma unroll
            for (int v = 0; v < DIM / 4; v++) {
                dst4[v] = make_float4(a_row[v * 4 + 0], a_row[v * 4 + 1], a_row[v * 4 + 2], a_row[v * 4 + 3]);
            }
        }
    }

    // Reseed slots (no warp shuffles needed)
    if (active && !is_normal) {
        const int inj_i = new_b - active_normal;
        int arch_env = env_id;
        int arch_snap = env_ctrl.arch_count_snapshot;
        if (params.num_envs > 1 && env_ctrl.stagnation_count >= 4 && (inj_i % 3 == 0)) {
            int sibling = (env_id + 1) % params.num_envs;
            int sib_snap = ctrl[sibling].arch_count_snapshot;
            if (sib_snap > 0) {
                arch_env = sibling;
                arch_snap = sib_snap;
            }
        }
        if (arch_snap <= 0) return;

        const int arch_slot = (int)(((size_t)inj_i * 37ULL + (size_t)env_id * 101ULL) % (size_t)arch_snap) % params.archive_capacity;
        const size_t global_arch_slot = (size_t)arch_env * (size_t)params.archive_capacity + (size_t)arch_slot;

        if (r == 0) {
            int a_act = archive_action[global_arch_slot];
            int a_par = archive_parent_idx[global_arch_slot];
            int a_dep = archive_depth[global_arch_slot];
            next_actions[env_next_offset] = a_act;
            tape_parents[env_next_offset] = a_par;
            tape_actions[env_next_offset] = a_act;
            tape_jump_depth[env_next_offset] = (arch_env << 16) | (a_dep & 0xFFFF);
        }

        const float4* src_a4 = (const float4*)(archive_a + global_arch_slot * mat_elems + r * DIM);
        float4* dst_a4 = (float4*)(next_frontier_a + env_next_offset * mat_elems + r * DIM);
        #pragma unroll
        for (int v = 0; v < DIM / 4; v++) dst_a4[v] = src_a4[v];

        if constexpr (HAS_B) {
            const float4* src_b4 = (const float4*)(archive_b + global_arch_slot * mat_elems + r * DIM);
            float4* dst_b4 = (float4*)(next_frontier_b + env_next_offset * mat_elems + r * DIM);
            #pragma unroll
            for (int v = 0; v < DIM / 4; v++) dst_b4[v] = src_b4[v];
        }
    }
}

__global__ void gather_reseed_general_matrix_kernel(
    const float* __restrict__ gemm_out_a,
    const float* __restrict__ gemm_out_b,
    const int* __restrict__ sorted_cand_idx,
    float* __restrict__ next_frontier_a,
    float* __restrict__ next_frontier_b,
    int* __restrict__ next_actions,
    int* __restrict__ tape_parents,
    int* __restrict__ tape_actions,
    int* __restrict__ tape_jump_depth,
    const float* __restrict__ archive_a,
    const float* __restrict__ archive_b,
    const int* __restrict__ archive_depth,
    const int* __restrict__ archive_action,
    const int* __restrict__ archive_parent_idx,
    const int* __restrict__ d_solve_flags,
    const GpuControllerState* __restrict__ ctrl,
    SwarmDeviceParams params,
    int cur_B_bound,
    int cands_per_env,
    int next_B
) {
    const int env_id = blockIdx.x;
    if (d_solve_flags[env_id] != 0) return;

    const GpuControllerState env_ctrl = ctrl[env_id];
    const int active_normal = env_ctrl.active_normal_count;
    const int reseed_count = env_ctrl.reseed_count;
    const int total_out = active_normal + reseed_count;

    // 1 warp per surviving slot
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int new_b = (blockIdx.y << 3) + warp_in_block;
    if (new_b >= total_out || new_b >= next_B) return;

    const int K = params.K;
    const int B = params.B;
    const size_t mat_elems = (size_t)params.dim * (size_t)params.dim;
    const size_t env_next_offset = (size_t)env_id * (size_t)B + (size_t)new_b;

    if (new_b < active_normal) {
        const int cand_in_env = sorted_cand_idx[(size_t)env_id * (size_t)cands_per_env + (size_t)new_b];
        const int parent_idx = cand_in_env / K;
        const int gen_idx = cand_in_env % K;

        if (lane == 0) {
            next_actions[env_next_offset] = gen_idx;
            tape_parents[env_next_offset] = parent_idx;
            tape_actions[env_next_offset] = gen_idx;
            tape_jump_depth[env_next_offset] = -1;
        }

        const size_t src_off = (((size_t)env_id * (size_t)K + (size_t)gen_idx) * (size_t)cur_B_bound + (size_t)parent_idx) * mat_elems;
        const float* src_a = gemm_out_a + src_off;
        float* dst_a = next_frontier_a + env_next_offset * mat_elems;
        for (size_t idx = (size_t)lane; idx < mat_elems; idx += 32) {
            dst_a[idx] = src_a[idx];
        }
        if (params.has_b && gemm_out_b && next_frontier_b) {
            const float* src_b = gemm_out_b + src_off;
            float* dst_b = next_frontier_b + env_next_offset * mat_elems;
            for (size_t idx = (size_t)lane; idx < mat_elems; idx += 32) {
                dst_b[idx] = src_b[idx];
            }
        }
    } else {
        const int inj_i = new_b - active_normal;
        int arch_env = env_id;
        int arch_snap = env_ctrl.arch_count_snapshot;
        if (params.num_envs > 1 && env_ctrl.stagnation_count >= 4 && (inj_i % 3 == 0)) {
            int sibling = (env_id + 1) % params.num_envs;
            int sib_snap = ctrl[sibling].arch_count_snapshot;
            if (sib_snap > 0) {
                arch_env = sibling;
                arch_snap = sib_snap;
            }
        }
        if (arch_snap <= 0) return;

        const int arch_slot = (int)(((size_t)inj_i * 37ULL + (size_t)env_id * 101ULL) % (size_t)arch_snap) % params.archive_capacity;
        const size_t global_arch_slot = (size_t)arch_env * (size_t)params.archive_capacity + (size_t)arch_slot;

        if (lane == 0) {
            int a_act = archive_action[global_arch_slot];
            int a_par = archive_parent_idx[global_arch_slot];
            int a_dep = archive_depth[global_arch_slot];
            next_actions[env_next_offset] = a_act;
            tape_parents[env_next_offset] = a_par;
            tape_actions[env_next_offset] = a_act;
            tape_jump_depth[env_next_offset] = (arch_env << 16) | (a_dep & 0xFFFF);
        }

        const float* src_a = archive_a + global_arch_slot * mat_elems;
        float* dst_a = next_frontier_a + env_next_offset * mat_elems;
        for (size_t idx = (size_t)lane; idx < mat_elems; idx += 32) {
            dst_a[idx] = src_a[idx];
        }
        if (params.has_b && archive_b && next_frontier_b) {
            const float* src_b = archive_b + global_arch_slot * mat_elems;
            float* dst_b = next_frontier_b + env_next_offset * mat_elems;
            for (size_t idx = (size_t)lane; idx < mat_elems; idx += 32) {
                dst_b[idx] = src_b[idx];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dedicated Post-Gather Milestone Archival Kernel (Stream-Ordered, Zero-Race)
// Archives up to 48 diverse slots from [0..active_normal_count) with physical depth+1.
// ---------------------------------------------------------------------------
__global__ void archive_milestones_kernel(
    const unsigned char* __restrict__ next_frontier_vec,
    const float* __restrict__ next_frontier_a,
    const float* __restrict__ next_frontier_b,
    const int* __restrict__ next_actions,
    const int* __restrict__ tape_parents,
    const unsigned long long* __restrict__ sorted_sort_keys,
    unsigned char* __restrict__ archive_vec,
    float* __restrict__ archive_a,
    float* __restrict__ archive_b,
    int* __restrict__ archive_depth,
    int* __restrict__ archive_action,
    float* __restrict__ archive_defect,
    int* __restrict__ archive_parent_idx,
    int* __restrict__ d_archive_count,
    const int* __restrict__ d_solve_flags,
    const GpuControllerState* __restrict__ ctrl,
    SwarmDeviceParams params,
    int cands_per_env,
    int physical_depth
) {
    const int env_id = blockIdx.x;
    if (env_id >= params.num_envs || d_solve_flags[env_id] != 0) return;

    const int active_normal = ctrl[env_id].active_normal_count;
    if (active_normal <= 0) return;

    // 2 warps (64 threads) per env; sample up to 48 milestones (16 elite + 32 strided)
    const int m_idx = threadIdx.x;
    if (m_idx >= 48) return;

    int b = -1;
    if (m_idx < 16) {
        b = m_idx;
    } else {
        int stride = active_normal / 32;
        if (stride < 1) stride = 1;
        b = 16 + (m_idx - 16) * stride;
    }
    if (b < 0 || b >= active_normal) return;

    unsigned long long key = sorted_sort_keys[(size_t)env_id * (size_t)cands_per_env + (size_t)b];
    float defect_val = __uint_as_float((unsigned int)(key >> 32));
    if (!isfinite(defect_val) || defect_val >= 1e8f) return;

    const int slot = atomicAdd(&d_archive_count[env_id], 1) % params.archive_capacity;
    const size_t global_slot = (size_t)env_id * (size_t)params.archive_capacity + (size_t)slot;
    const size_t front_slot = (size_t)env_id * (size_t)params.B + (size_t)b;

    archive_depth[global_slot] = physical_depth;
    archive_action[global_slot] = next_actions[front_slot];
    archive_defect[global_slot] = defect_val;
    archive_parent_idx[global_slot] = tape_parents[front_slot];

    if (params.transform_type == TRANSFORM_DISCRETE_VECTOR) {
        const unsigned char* src = next_frontier_vec + front_slot * (size_t)params.dim;
        unsigned char* dst = archive_vec + global_slot * (size_t)params.dim;
        for (int x = 0; x < params.dim; x++) dst[x] = src[x];
    } else {
        const size_t mat_elems = (size_t)params.dim * (size_t)params.dim;
        const float* src_a = next_frontier_a + front_slot * mat_elems;
        float* dst_a = archive_a + global_slot * mat_elems;
        for (size_t i = 0; i < mat_elems; i++) dst_a[i] = src_a[i];
        if (params.has_b && next_frontier_b && archive_b) {
            const float* src_b = next_frontier_b + front_slot * mat_elems;
            float* dst_b = archive_b + global_slot * mat_elems;
            for (size_t i = 0; i < mat_elems; i++) dst_b[i] = src_b[i];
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
    int tape_capacity;
    float hash_delta;
    float solve_threshold;
    int num_envs;
    int has_b;
    unsigned int base_epoch;
    int h_inv_table[MAX_GENS];

    cublasHandle_t cublas;
    cudaStream_t stream;
    cudaEvent_t depth_events[EVENT_RING_SIZE];

    // Context-local parameter buffers (replaces file-scope __constant__ globals)
    float* d_target_mask;
    float* d_proj;
    int* d_inv_table;
    unsigned char* d_idempotent;
    uint64_t* d_env_salts;
    float* d_stacked_gens;
    float* d_gen_invs;

    // Initial state backups for re-entrant search() calls
    float* d_init_a;
    float* d_init_b;
    unsigned char* d_init_vec_u8;

    // GPU VRAM Ping-Pong Buffers (Matrix Mode, AoS [E][B][d][d])
    float* d_frontier_a[2];
    float* d_frontier_b[2];
    int* d_frontier_action[2];

    // GPU VRAM Ping-Pong Buffers (Transition Vector Mode)
    unsigned char* d_frontier_vec[2];
    unsigned char* d_gen_vecs_u8;
    unsigned char* d_target_vec_u8;
    unsigned char* d_archive_vec;

    // Preallocated GEMM buffers (only used when d != 8 && d != 16)
    float* d_gemm_out_a;
    float* d_gemm_out_b;
    float* d_gemm_tmp;

    // Sorting & Per-Env Beam Tracking
    unsigned long long* d_cand_sort_keys;
    unsigned long long* d_sorted_sort_keys;
    int* d_cand_indices;
    int* d_sorted_indices;
    int* d_segment_offsets;
    void* d_temp_storage;
    size_t temp_storage_bytes;
    int* d_env_cur_B[2];

    // GPU Transposition Hash Table
    unsigned long long* d_hash_table;
    size_t total_hash_slots;
    size_t env_hash_size;

    // On-Chip Controller State
    GpuControllerState* d_controller_state;
    GpuControllerState* h_pinned_controller_state;

    // On-Chip Go-Explore Milestone Archive
    int archive_capacity;
    int* d_archive_count;
    float* d_archive_a;
    float* d_archive_b;
    int* d_archive_depth;
    int* d_archive_action;
    float* d_archive_defect;
    int* d_archive_parent;

    // Device-Resident Solve & Winner State + Pinned Status Ring
    int* d_solve_flags;
    float* d_best_defects;
    float* h_pinned_best_defects;
    DeviceWinnerState* d_winner;
    DeviceWinnerState* h_status_ring[EVENT_RING_SIZE];

    // Host & Device Backtracking Tape
    int* d_parent_tape;
    int* d_action_tape;
    int* d_jump_depth;
    int* h_parent_tape;
    int* h_action_tape;
    int* h_jump_depth;
};

// ---------------------------------------------------------------------------
// Helpers: Hash Table Sizing, Tape Clamping, Templated Kernel Launchers
// ---------------------------------------------------------------------------
static size_t compute_hash_slots_per_env(size_t free_bytes, int E, int B, int K) {
    size_t max_budget = free_bytes / 4;
    size_t two_gb = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    if (max_budget > two_gb) max_budget = two_gb;
    if (max_budget < (size_t)E * (1ULL << 15) * sizeof(unsigned long long)) {
        return (1ULL << 15);
    }

    size_t target_per_env = (size_t)B * (size_t)K * 8ULL;
    if (target_per_env < (1ULL << 20)) target_per_env = (1ULL << 20);
    if (target_per_env > (1ULL << 26)) target_per_env = (1ULL << 26);

    size_t max_per_env = (max_budget / (size_t)E) / sizeof(unsigned long long);
    size_t cap = (target_per_env < max_per_env) ? target_per_env : max_per_env;
    size_t p2 = (1ULL << 15);
    while ((p2 << 1) <= cap) {
        p2 <<= 1;
    }
    return p2;
}

static void clamp_tape_scale(size_t free_bytes, int tape_depth, int& E, int& B) {
    size_t max_tape_bytes = free_bytes / 4;
    size_t tape_bytes_per_state = (size_t)tape_depth * 12ULL;
    if (tape_bytes_per_state > 0) {
        size_t max_total_states = max_tape_bytes / tape_bytes_per_state;
        if ((size_t)E * (size_t)B > max_total_states) {
            E = (int)(max_total_states / (size_t)B);
            if (E < 1) {
                E = 1;
                B = (int)max_total_states;
                if (B < 1024) B = 1024;
            }
        }
    }
}

template <int MAX_D>
static cudaError_t launch_vector_eval_loss(
    int loss_mode,
    int grid_size,
    int block_size,
    cudaStream_t stream,
    const unsigned char* frontier_vec,
    const int* parent_actions,
    const int* d_env_cur_B,
    unsigned long long* out_sort_keys,
    int* out_cand_indices,
    int* d_solve_flags,
    DeviceWinnerState* d_winner,
    float* d_best_defects,
    const GpuControllerState* ctrl,
    const SwarmDeviceParams& params,
    int cur_B_bound,
    int depth
) {
    switch (loss_mode) {
        case LOSS_PAIRWISE_SYNCHRONIZING:
            warp_transition_vector_kernel<MAX_D, LOSS_PAIRWISE_SYNCHRONIZING><<<grid_size, block_size, 0, stream>>>(
                frontier_vec, parent_actions, d_env_cur_B, out_sort_keys, out_cand_indices,
                d_solve_flags, d_winner, d_best_defects, ctrl, params, cur_B_bound, depth);
            break;
        case LOSS_IMAGE_DEFECT:
            warp_transition_vector_kernel<MAX_D, LOSS_IMAGE_DEFECT><<<grid_size, block_size, 0, stream>>>(
                frontier_vec, parent_actions, d_env_cur_B, out_sort_keys, out_cand_indices,
                d_solve_flags, d_winner, d_best_defects, ctrl, params, cur_B_bound, depth);
            break;
        default:
            warp_transition_vector_kernel<MAX_D, LOSS_DISCRETE_HAMMING><<<grid_size, block_size, 0, stream>>>(
                frontier_vec, parent_actions, d_env_cur_B, out_sort_keys, out_cand_indices,
                d_solve_flags, d_winner, d_best_defects, ctrl, params, cur_B_bound, depth);
            break;
    }
    return cudaGetLastError();
}

template <int DIM, bool IS_CONJUGACY, bool HAS_B>
static cudaError_t launch_small_matrix_eval_loss(
    int loss_mode,
    int grid_size,
    int block_size,
    size_t smem_bytes,
    cudaStream_t stream,
    const float* frontier_a,
    const float* frontier_b,
    const int* parent_actions,
    const int* d_env_cur_B,
    unsigned long long* out_sort_keys,
    int* out_cand_indices,
    int* d_solve_flags,
    DeviceWinnerState* d_winner,
    float* d_best_defects,
    const GpuControllerState* ctrl,
    const SwarmDeviceParams& params,
    int cur_B_bound,
    int depth
) {
    switch (loss_mode) {
        case LOSS_LIE_SOLVABILITY:
            warp_matrix_eval_kernel<DIM, IS_CONJUGACY, HAS_B, LOSS_LIE_SOLVABILITY><<<grid_size, block_size, smem_bytes, stream>>>(
                frontier_a, frontier_b, parent_actions, d_env_cur_B, out_sort_keys, out_cand_indices,
                d_solve_flags, d_winner, d_best_defects, ctrl, params, cur_B_bound, depth);
            break;
        case LOSS_SYMPLECTIC_IDENTITY:
            warp_matrix_eval_kernel<DIM, IS_CONJUGACY, HAS_B, LOSS_SYMPLECTIC_IDENTITY><<<grid_size, block_size, smem_bytes, stream>>>(
                frontier_a, frontier_b, parent_actions, d_env_cur_B, out_sort_keys, out_cand_indices,
                d_solve_flags, d_winner, d_best_defects, ctrl, params, cur_B_bound, depth);
            break;
        case LOSS_SPECTRAL_DIAGONAL:
            warp_matrix_eval_kernel<DIM, IS_CONJUGACY, HAS_B, LOSS_SPECTRAL_DIAGONAL><<<grid_size, block_size, smem_bytes, stream>>>(
                frontier_a, frontier_b, parent_actions, d_env_cur_B, out_sort_keys, out_cand_indices,
                d_solve_flags, d_winner, d_best_defects, ctrl, params, cur_B_bound, depth);
            break;
        case LOSS_SUBSPACE_CONTAINMENT:
            warp_matrix_eval_kernel<DIM, IS_CONJUGACY, HAS_B, LOSS_SUBSPACE_CONTAINMENT><<<grid_size, block_size, smem_bytes, stream>>>(
                frontier_a, frontier_b, parent_actions, d_env_cur_B, out_sort_keys, out_cand_indices,
                d_solve_flags, d_winner, d_best_defects, ctrl, params, cur_B_bound, depth);
            break;
        case LOSS_PAIRWISE_SYNCHRONIZING:
            warp_matrix_eval_kernel<DIM, IS_CONJUGACY, HAS_B, LOSS_PAIRWISE_SYNCHRONIZING><<<grid_size, block_size, smem_bytes, stream>>>(
                frontier_a, frontier_b, parent_actions, d_env_cur_B, out_sort_keys, out_cand_indices,
                d_solve_flags, d_winner, d_best_defects, ctrl, params, cur_B_bound, depth);
            break;
        default:
            warp_matrix_eval_kernel<DIM, IS_CONJUGACY, HAS_B, LOSS_TARGET_MATRIX><<<grid_size, block_size, smem_bytes, stream>>>(
                frontier_a, frontier_b, parent_actions, d_env_cur_B, out_sort_keys, out_cand_indices,
                d_solve_flags, d_winner, d_best_defects, ctrl, params, cur_B_bound, depth);
            break;
    }
    return cudaGetLastError();
}

static int reconstruct_tape_word(
    const int* h_parent_tape,
    const int* h_action_tape,
    const int* h_jump_depth,
    int E,
    int B,
    int start_depth,
    int start_parent,
    int start_env,
    int initial_action,
    bool has_initial_action,
    int* out_word,
    int out_word_capacity
) {
    std::vector<int> path;
    path.reserve((size_t)start_depth + 4);
    if (has_initial_action) {
        path.push_back(initial_action);
    }
    int curr_p = start_parent;
    int curr_d = start_depth;
    int curr_env = start_env;
    int guard_steps = 0;
    const int max_guard = (start_depth + 1) * 4 + 64;

    while (curr_d > 0 && guard_steps < max_guard) {
        guard_steps++;
        int tape_d = curr_d - 1;
        if (curr_env < 0 || curr_env >= E || curr_p < 0 || curr_p >= B) break;
        size_t tape_idx = ((size_t)tape_d * (size_t)E + (size_t)curr_env) * (size_t)B + (size_t)curr_p;
        int jump = h_jump_depth[tape_idx];
        int p = h_parent_tape[tape_idx];
        int a = h_action_tape[tape_idx];
        path.push_back(a);
        curr_p = p;
        if (jump >= 0) {
            int jump_d = jump & 0xFFFF;
            int jump_env = (jump >> 16) & 0xFFFF;
            if (jump_d < 1 || jump_d > curr_d || jump_env < 0 || jump_env >= E) {
                break;
            }
            curr_env = jump_env;
            curr_d = jump_d - 1;
        } else {
            curr_d = tape_d;
        }
    }

    std::reverse(path.begin(), path.end());
    int path_len = (int)path.size();
    if (out_word != nullptr && out_word_capacity > 0) {
        int copy_n = (path_len < out_word_capacity) ? path_len : out_word_capacity;
        for (int i = 0; i < copy_n; i++) {
            out_word[i] = path[i];
        }
        return copy_n;
    }
    return path_len;
}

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
        if (d > MAX_MAT_DIM) return NULL;
    }

    CudaSwarmContext* ctx = (CudaSwarmContext*)calloc(1, sizeof(CudaSwarmContext));
    if (!ctx) return NULL;

    ctx->config = *config;
    ctx->beam_width = beam_width;
    ctx->max_depth = max_depth;
    ctx->hash_delta = (hash_delta > 0.0f) ? hash_delta : 1e-3f;
    ctx->solve_threshold = solve_threshold;

    int E = (config->num_envs > 0) ? config->num_envs : 1;
    ctx->num_envs = E;
    ctx->base_epoch = 1u;

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess ||
        cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(ctx->cublas, ctx->stream) != CUBLAS_STATUS_SUCCESS) {
        serrex_cuda_swarm_destroy(ctx);
        return NULL;
    }
    for (int i = 0; i < EVENT_RING_SIZE; i++) {
        if (cudaEventCreateWithFlags(&ctx->depth_events[i], cudaEventDisableTiming) != cudaSuccess) {
            serrex_cuda_swarm_destroy(ctx);
            return NULL;
        }
    }

    int B = beam_width;

    // 1. Per-context parameter buffers
    if (cudaMalloc(&ctx->d_inv_table, (size_t)K * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&ctx->d_idempotent, (size_t)K * sizeof(unsigned char)) != cudaSuccess ||
        cudaMalloc(&ctx->d_env_salts, (size_t)E * sizeof(uint64_t)) != cudaSuccess) {
        serrex_cuda_swarm_destroy(ctx);
        return NULL;
    }
    for (int k = 0; k < K; k++) {
        ctx->h_inv_table[k] = config->inverse_table ? config->inverse_table[k] : NO_INVERSE;
    }
    if (cudaMemcpy(ctx->d_inv_table, ctx->h_inv_table, (size_t)K * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
        serrex_cuda_swarm_destroy(ctx);
        return NULL;
    }
    if (config->idempotent_mask) {
        if (cudaMemcpy(ctx->d_idempotent, config->idempotent_mask, (size_t)K * sizeof(unsigned char), cudaMemcpyHostToDevice) != cudaSuccess) {
            serrex_cuda_swarm_destroy(ctx);
            return NULL;
        }
    } else {
        if (cudaMemset(ctx->d_idempotent, 0, (size_t)K * sizeof(unsigned char)) != cudaSuccess) {
            serrex_cuda_swarm_destroy(ctx);
            return NULL;
        }
    }

    std::vector<uint64_t> h_salts(E);
    for (int e = 0; e < E; e++) {
        h_salts[e] = splitmix64(0x9e3779b97f4a7c15ULL * (uint64_t)(e + 1));
    }
    if (cudaMemcpy(ctx->d_env_salts, h_salts.data(), (size_t)E * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        serrex_cuda_swarm_destroy(ctx);
        return NULL;
    }

    // 2. State & Frontier Allocation
    ctx->archive_capacity = ARCHIVE_CAPACITY;
    if (config->transform_type == TRANSFORM_DISCRETE_VECTOR) {
        size_t frontier_bytes = (size_t)E * (size_t)B * (size_t)d;
        for (int i = 0; i < 2; i++) {
            if (cudaMalloc(&ctx->d_frontier_vec[i], frontier_bytes) != cudaSuccess ||
                cudaMemset(ctx->d_frontier_vec[i], 0, frontier_bytes) != cudaSuccess) {
                serrex_cuda_swarm_destroy(ctx);
                return NULL;
            }
        }
        if (cudaMalloc(&ctx->d_gen_vecs_u8, (size_t)K * (size_t)d) != cudaSuccess ||
            cudaMalloc(&ctx->d_init_vec_u8, (size_t)d) != cudaSuccess) {
            serrex_cuda_swarm_destroy(ctx);
            return NULL;
        }
        if (config->gen_vecs_u8) {
            if (cudaMemcpy(ctx->d_gen_vecs_u8, config->gen_vecs_u8, (size_t)K * (size_t)d, cudaMemcpyHostToDevice) != cudaSuccess) {
                serrex_cuda_swarm_destroy(ctx);
                return NULL;
            }
        } else {
            if (cudaMemset(ctx->d_gen_vecs_u8, 0, (size_t)K * (size_t)d) != cudaSuccess) {
                serrex_cuda_swarm_destroy(ctx);
                return NULL;
            }
        }

        if (config->target_vec_u8) {
            if (cudaMalloc(&ctx->d_target_vec_u8, (size_t)d) != cudaSuccess ||
                cudaMemcpy(ctx->d_target_vec_u8, config->target_vec_u8, (size_t)d, cudaMemcpyHostToDevice) != cudaSuccess) {
                serrex_cuda_swarm_destroy(ctx);
                return NULL;
            }
        } else {
            ctx->d_target_vec_u8 = nullptr; // Device uses identity (unsigned char)x fallback
        }

        std::vector<unsigned char> init_vec(d);
        if (config->init_vec_u8) {
            memcpy(init_vec.data(), config->init_vec_u8, d);
        } else {
            for (int i = 0; i < d; i++) init_vec[i] = (unsigned char)i;
        }
        if (cudaMemcpy(ctx->d_init_vec_u8, init_vec.data(), (size_t)d, cudaMemcpyHostToDevice) != cudaSuccess) {
            serrex_cuda_swarm_destroy(ctx);
            return NULL;
        }

        size_t arch_vec_bytes = (size_t)E * (size_t)ctx->archive_capacity * (size_t)d;
        if (cudaMalloc(&ctx->d_archive_vec, arch_vec_bytes) != cudaSuccess ||
            cudaMemset(ctx->d_archive_vec, 0, arch_vec_bytes) != cudaSuccess) {
            serrex_cuda_swarm_destroy(ctx);
            return NULL;
        }
    } else {
        size_t mat_elems = (size_t)d * (size_t)d;
        size_t mat_bytes = mat_elems * sizeof(float);

        if (cudaMalloc(&ctx->d_target_mask, mat_bytes) != cudaSuccess ||
            cudaMalloc(&ctx->d_proj, (size_t)HASH_M * mat_bytes) != cudaSuccess ||
            cudaMalloc(&ctx->d_stacked_gens, (size_t)K * mat_bytes) != cudaSuccess ||
            cudaMalloc(&ctx->d_init_a, mat_bytes) != cudaSuccess) {
            serrex_cuda_swarm_destroy(ctx);
            return NULL;
        }

        if (config->target_mask) {
            if (cudaMemcpy(ctx->d_target_mask, config->target_mask, mat_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                serrex_cuda_swarm_destroy(ctx);
                return NULL;
            }
        } else {
            if (cudaMemset(ctx->d_target_mask, 0, mat_bytes) != cudaSuccess) {
                serrex_cuda_swarm_destroy(ctx);
                return NULL;
            }
        }

        // Deterministic local SplitMix64 projection matrix (zero-initialized, full d*d size)
        std::vector<float> h_proj((size_t)HASH_M * mat_elems, 0.0f);
        uint64_t rng = 42ULL;
        for (int m = 0; m < HASH_M; m++) {
            float norm = 0.0f;
            for (size_t i = 0; i < mat_elems; i++) {
                rng = splitmix64(rng);
                double u = (double)(rng >> 11) * (1.0 / 9007199254740992.0);
                float val = (float)(u - 0.5);
                h_proj[(size_t)m * mat_elems + i] = val;
                norm += val * val;
            }
            norm = sqrtf(norm > 1e-8f ? norm : 1.0f);
            for (size_t i = 0; i < mat_elems; i++) {
                h_proj[(size_t)m * mat_elems + i] /= norm;
            }
        }
        if (cudaMemcpy(ctx->d_proj, h_proj.data(), (size_t)HASH_M * mat_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            serrex_cuda_swarm_destroy(ctx);
            return NULL;
        }

        if (config->generators) {
            if (cudaMemcpy(ctx->d_stacked_gens, config->generators, (size_t)K * mat_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                serrex_cuda_swarm_destroy(ctx);
                return NULL;
            }
        } else {
            if (cudaMemset(ctx->d_stacked_gens, 0, (size_t)K * mat_bytes) != cudaSuccess) {
                serrex_cuda_swarm_destroy(ctx);
                return NULL;
            }
        }

        if (config->gen_invs) {
            if (cudaMalloc(&ctx->d_gen_invs, (size_t)K * mat_bytes) != cudaSuccess ||
                cudaMemcpy(ctx->d_gen_invs, config->gen_invs, (size_t)K * mat_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                serrex_cuda_swarm_destroy(ctx);
                return NULL;
            }
        }

        bool has_b = false;
        if (config->transform_type == TRANSFORM_CONJUGACY_PAIR && config->init_b != nullptr) {
            for (size_t i = 0; i < mat_elems; i++) {
                if (fabsf(config->init_b[i]) > 1e-6f) {
                    has_b = true;
                    break;
                }
            }
        }
        ctx->has_b = has_b ? 1 : 0;

        size_t frontier_bytes = (size_t)E * (size_t)B * mat_bytes;
        for (int i = 0; i < 2; i++) {
            if (cudaMalloc(&ctx->d_frontier_a[i], frontier_bytes) != cudaSuccess ||
                cudaMemset(ctx->d_frontier_a[i], 0, frontier_bytes) != cudaSuccess) {
                serrex_cuda_swarm_destroy(ctx);
                return NULL;
            }
            if (has_b) {
                if (cudaMalloc(&ctx->d_frontier_b[i], frontier_bytes) != cudaSuccess ||
                    cudaMemset(ctx->d_frontier_b[i], 0, frontier_bytes) != cudaSuccess) {
                    serrex_cuda_swarm_destroy(ctx);
                    return NULL;
                }
            }
        }

        if (config->init_a) {
            if (cudaMemcpy(ctx->d_init_a, config->init_a, mat_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                serrex_cuda_swarm_destroy(ctx);
                return NULL;
            }
        } else {
            if (cudaMemset(ctx->d_init_a, 0, mat_bytes) != cudaSuccess) {
                serrex_cuda_swarm_destroy(ctx);
                return NULL;
            }
        }
        if (has_b) {
            if (cudaMalloc(&ctx->d_init_b, mat_bytes) != cudaSuccess ||
                cudaMemcpy(ctx->d_init_b, config->init_b, mat_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                serrex_cuda_swarm_destroy(ctx);
                return NULL;
            }
        }

        // Only allocate GEMM intermediate buffers for general d != 8 && d != 16
        if (d != 8 && d != 16) {
            size_t gemm_bytes = (size_t)E * (size_t)K * (size_t)B * mat_bytes;
            if (cudaMalloc(&ctx->d_gemm_out_a, gemm_bytes) != cudaSuccess) {
                serrex_cuda_swarm_destroy(ctx);
                return NULL;
            }
            if (has_b) {
                if (cudaMalloc(&ctx->d_gemm_out_b, gemm_bytes) != cudaSuccess) {
                    serrex_cuda_swarm_destroy(ctx);
                    return NULL;
                }
            }
            if (config->transform_type == TRANSFORM_CONJUGACY_PAIR) {
                size_t tmp_bytes = (size_t)B * mat_bytes;
                if (cudaMalloc(&ctx->d_gemm_tmp, tmp_bytes) != cudaSuccess) {
                    serrex_cuda_swarm_destroy(ctx);
                    return NULL;
                }
            }
        }

        size_t arch_mat_bytes = (size_t)E * (size_t)ctx->archive_capacity * mat_bytes;
        if (cudaMalloc(&ctx->d_archive_a, arch_mat_bytes) != cudaSuccess) {
            serrex_cuda_swarm_destroy(ctx);
            return NULL;
        }
        if (has_b) {
            if (cudaMalloc(&ctx->d_archive_b, arch_mat_bytes) != cudaSuccess) {
                serrex_cuda_swarm_destroy(ctx);
                return NULL;
            }
        }
    }

    // 3. Frontier Action Metadata & Per-Env Beam Widths
    for (int i = 0; i < 2; i++) {
        if (cudaMalloc(&ctx->d_frontier_action[i], (size_t)E * (size_t)B * sizeof(int)) != cudaSuccess ||
            cudaMemset(ctx->d_frontier_action[i], 0, (size_t)E * (size_t)B * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&ctx->d_env_cur_B[i], (size_t)E * sizeof(int)) != cudaSuccess) {
            serrex_cuda_swarm_destroy(ctx);
            return NULL;
        }
    }

    // 4. Sorting Buffers
    size_t total_cand = (size_t)E * (size_t)B * (size_t)K;
    if (cudaMalloc(&ctx->d_cand_sort_keys, total_cand * sizeof(unsigned long long)) != cudaSuccess ||
        cudaMalloc(&ctx->d_sorted_sort_keys, total_cand * sizeof(unsigned long long)) != cudaSuccess ||
        cudaMalloc(&ctx->d_cand_indices, total_cand * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&ctx->d_sorted_indices, total_cand * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&ctx->d_segment_offsets, (size_t)(E + 1) * sizeof(int)) != cudaSuccess) {
        serrex_cuda_swarm_destroy(ctx);
        return NULL;
    }

    ctx->temp_storage_bytes = 0;
    if (E <= 16) {
        if (cub::DeviceRadixSort::SortPairs(
                NULL, ctx->temp_storage_bytes,
                ctx->d_cand_sort_keys, ctx->d_sorted_sort_keys,
                ctx->d_cand_indices, ctx->d_sorted_indices,
                B * K, 16, 64, ctx->stream) != cudaSuccess) {
            serrex_cuda_swarm_destroy(ctx);
            return NULL;
        }
    } else {
        if (cub::DeviceSegmentedRadixSort::SortPairs(
                NULL, ctx->temp_storage_bytes,
                ctx->d_cand_sort_keys, ctx->d_sorted_sort_keys,
                ctx->d_cand_indices, ctx->d_sorted_indices,
                (int)total_cand, E,
                ctx->d_segment_offsets, ctx->d_segment_offsets + 1,
                16, 64, ctx->stream) != cudaSuccess) {
            serrex_cuda_swarm_destroy(ctx);
            return NULL;
        }
    }
    if (cudaMalloc(&ctx->d_temp_storage, ctx->temp_storage_bytes) != cudaSuccess) {
        serrex_cuda_swarm_destroy(ctx);
        return NULL;
    }

    // 5. Dynamic Epoch-Tagged Hash Table
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        free_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    }
    ctx->env_hash_size = compute_hash_slots_per_env(free_bytes, E, B, K);
    ctx->total_hash_slots = ctx->env_hash_size * (size_t)E;
    if (cudaMalloc(&ctx->d_hash_table, ctx->total_hash_slots * sizeof(unsigned long long)) != cudaSuccess ||
        cudaMemset(ctx->d_hash_table, 0, ctx->total_hash_slots * sizeof(unsigned long long)) != cudaSuccess) {
        serrex_cuda_swarm_destroy(ctx);
        return NULL;
    }

    // 6. Controller State & Milestone Archive Metadata
    if (cudaMalloc(&ctx->d_controller_state, (size_t)E * sizeof(GpuControllerState)) != cudaSuccess ||
        cudaHostAlloc((void**)&ctx->h_pinned_controller_state, (size_t)E * sizeof(GpuControllerState), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&ctx->d_archive_depth, (size_t)E * (size_t)ctx->archive_capacity * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&ctx->d_archive_action, (size_t)E * (size_t)ctx->archive_capacity * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&ctx->d_archive_defect, (size_t)E * (size_t)ctx->archive_capacity * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_archive_parent, (size_t)E * (size_t)ctx->archive_capacity * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&ctx->d_archive_count, (size_t)E * sizeof(int)) != cudaSuccess ||
        cudaMemset(ctx->d_archive_count, 0, (size_t)E * sizeof(int)) != cudaSuccess) {
        serrex_cuda_swarm_destroy(ctx);
        return NULL;
    }

    // 7. Device-Resident Flags & Pinned Winner Ring
    if (cudaMalloc(&ctx->d_solve_flags, (size_t)E * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&ctx->d_best_defects, (size_t)E * sizeof(float)) != cudaSuccess ||
        cudaHostAlloc((void**)&ctx->h_pinned_best_defects, (size_t)E * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&ctx->d_winner, sizeof(DeviceWinnerState)) != cudaSuccess) {
        serrex_cuda_swarm_destroy(ctx);
        return NULL;
    }
    for (int i = 0; i < EVENT_RING_SIZE; i++) {
        if (cudaHostAlloc((void**)&ctx->h_status_ring[i], sizeof(DeviceWinnerState), cudaHostAllocDefault) != cudaSuccess) {
            serrex_cuda_swarm_destroy(ctx);
            return NULL;
        }
    }

    // 8. Backtracking Tape (supports 1.5x plateau horizon extension)
    int tape_capacity = (int)(max_depth * 1.5f) + 16;
    ctx->tape_capacity = tape_capacity;
    size_t tape_entries = (size_t)tape_capacity * (size_t)E * (size_t)B;
    if (cudaMalloc(&ctx->d_parent_tape, tape_entries * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&ctx->d_action_tape, tape_entries * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&ctx->d_jump_depth, tape_entries * sizeof(int)) != cudaSuccess) {
        serrex_cuda_swarm_destroy(ctx);
        return NULL;
    }
    ctx->h_parent_tape = (int*)malloc(tape_entries * sizeof(int));
    ctx->h_action_tape = (int*)malloc(tape_entries * sizeof(int));
    ctx->h_jump_depth = (int*)malloc(tape_entries * sizeof(int));
    if (!ctx->h_parent_tape || !ctx->h_action_tape || !ctx->h_jump_depth) {
        serrex_cuda_swarm_destroy(ctx);
        return NULL;
    }

    return ctx;
}

// ---------------------------------------------------------------------------
// Native CUDA Multi-Depth Search Engine
// ---------------------------------------------------------------------------
int serrex_cuda_swarm_search(
    CudaSwarmContext* ctx,
    int max_steps,
    float timeout_sec,
    int* out_word,
    int out_word_capacity,
    CudaSwarmStats* out_stats
) {
    if (!ctx || max_steps <= 0) return 0;

    int d = ctx->config.dim;
    int K = ctx->config.num_generators;
    int B = ctx->beam_width;
    int E = ctx->num_envs;

    int base_limit = (max_steps < ctx->tape_capacity) ? max_steps : ctx->tape_capacity;
    int extended_limit = (int)(max_steps * 1.5f);
    if (extended_limit < base_limit) extended_limit = base_limit;
    if (extended_limit > ctx->tape_capacity) extended_limit = ctx->tape_capacity;
    int search_depth = base_limit;

    // Re-entrant search reset: increment base_epoch (or zero hash table on wrap)
    if (ctx->base_epoch >= 60000u) {
        CHECK_CUDA_INT(cudaMemsetAsync(ctx->d_hash_table, 0, ctx->total_hash_slots * sizeof(unsigned long long), ctx->stream));
        ctx->base_epoch = 1u;
    }

    // Re-initialize frontier 0 ground states and metadata for all environments
    if (ctx->config.transform_type == TRANSFORM_DISCRETE_VECTOR) {
        CHECK_CUDA_INT(cudaMemsetAsync(ctx->d_frontier_vec[0], 0, (size_t)E * (size_t)B * (size_t)d, ctx->stream));
        for (int e = 0; e < E; e++) {
            CHECK_CUDA_INT(cudaMemcpyAsync(
                ctx->d_frontier_vec[0] + (size_t)e * (size_t)B * (size_t)d,
                ctx->d_init_vec_u8, (size_t)d, cudaMemcpyDeviceToDevice, ctx->stream));
        }
    } else {
        size_t mat_bytes = (size_t)d * (size_t)d * sizeof(float);
        CHECK_CUDA_INT(cudaMemsetAsync(ctx->d_frontier_a[0], 0, (size_t)E * (size_t)B * mat_bytes, ctx->stream));
        if (ctx->has_b) {
            CHECK_CUDA_INT(cudaMemsetAsync(ctx->d_frontier_b[0], 0, (size_t)E * (size_t)B * mat_bytes, ctx->stream));
        }
        for (int e = 0; e < E; e++) {
            CHECK_CUDA_INT(cudaMemcpyAsync(
                ctx->d_frontier_a[0] + (size_t)e * (size_t)B * (size_t)(d * d),
                ctx->d_init_a, mat_bytes, cudaMemcpyDeviceToDevice, ctx->stream));
            if (ctx->has_b) {
                CHECK_CUDA_INT(cudaMemcpyAsync(
                    ctx->d_frontier_b[0] + (size_t)e * (size_t)B * (size_t)(d * d),
                    ctx->d_init_b, mat_bytes, cudaMemcpyDeviceToDevice, ctx->stream));
            }
        }
    }

    CHECK_CUDA_INT(cudaMemsetAsync(ctx->d_frontier_action[0], 0, (size_t)E * (size_t)B * sizeof(int), ctx->stream));
    CHECK_CUDA_INT(cudaMemsetAsync(ctx->d_solve_flags, 0, (size_t)E * sizeof(int), ctx->stream));
    CHECK_CUDA_INT(cudaMemsetAsync(ctx->d_archive_count, 0, (size_t)E * sizeof(int), ctx->stream));
    CHECK_CUDA_INT(cudaMemsetAsync(ctx->d_jump_depth, 0xff, (size_t)extended_limit * (size_t)E * (size_t)B * sizeof(int), ctx->stream));

    DeviceWinnerState init_winner = {0, 0, -1, -1, 1e9f, 0};
    CHECK_CUDA_INT(cudaMemcpyAsync(ctx->d_winner, &init_winner, sizeof(DeviceWinnerState), cudaMemcpyHostToDevice, ctx->stream));

    std::vector<int> init_cur_B(E, 1);
    CHECK_CUDA_INT(cudaMemcpyAsync(ctx->d_env_cur_B[0], init_cur_B.data(), (size_t)E * sizeof(int), cudaMemcpyHostToDevice, ctx->stream));

    std::vector<float> init_defects(E, 1e9f);
    CHECK_CUDA_INT(cudaMemcpyAsync(ctx->d_best_defects, init_defects.data(), (size_t)E * sizeof(float), cudaMemcpyHostToDevice, ctx->stream));

    std::vector<GpuControllerState> init_ctrls(E);
    for (int e = 0; e < E; e++) {
        memset(&init_ctrls[e], 0, sizeof(GpuControllerState));
        init_ctrls[e].prev_best = 1e9f;
        init_ctrls[e].best_defect = 1e9f;
        init_ctrls[e].min_var = 1e9f;
        init_ctrls[e].hash_epoch = ctx->base_epoch;
    }
    CHECK_CUDA_INT(cudaMemcpyAsync(ctx->d_controller_state, init_ctrls.data(), (size_t)E * sizeof(GpuControllerState), cudaMemcpyHostToDevice, ctx->stream));

    SwarmDeviceParams params{};
    params.target_mask = ctx->d_target_mask;
    params.proj = ctx->d_proj;
    params.inv_table = ctx->d_inv_table;
    params.idempotent = ctx->d_idempotent;
    params.env_salts = ctx->d_env_salts;
    params.gen_vecs = ctx->d_gen_vecs_u8;
    params.target_vec = ctx->d_target_vec_u8;
    params.stacked_gens = ctx->d_stacked_gens;
    params.gen_invs = ctx->d_gen_invs;
    params.hash_table = ctx->d_hash_table;
    params.env_hash_size = ctx->env_hash_size;
    params.env_hash_mask = ctx->env_hash_size - 1;
    params.num_envs = E;
    params.B = B;
    params.K = K;
    params.dim = d;
    params.transform_type = ctx->config.transform_type;
    params.loss_mode = ctx->config.loss_mode;
    params.target_rank = ctx->config.target_rank;
    params.base_norm = ctx->config.base_norm;
    params.hash_delta = ctx->hash_delta;
    params.solve_threshold = ctx->solve_threshold;
    params.base_archive_ratio = ctx->config.archive_ratio;
    params.base_stagnation_limit = ctx->config.stagnation_limit;
    params.archive_capacity = ctx->archive_capacity;
    params.has_b = ctx->has_b;

    struct timespec t_start, t_now;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    std::vector<long long> cumulative_nodes((size_t)extended_limit, 0);
    long long running_nodes = 0;
    int solved = 0;
    int synced_depth = -1;
    int last_enqueued_depth = -1;

    int in_buf = 0;
    int out_buf = 1;
    int cur_B_bound = 1;

    float alpha = 1.0f;
    float beta = 0.0f;

    for (int depth = 0; depth < search_depth; depth++) {
        int cands_per_env = cur_B_bound * K;
        size_t total_cand = (size_t)E * (size_t)cands_per_env;
        running_nodes += (long long)total_cand;
        cumulative_nodes[depth] = running_nodes;
        last_enqueued_depth = depth;

        const int block_size = 256;

        // 1 & 2. Expansion, Defect Evaluation, and Epoch Hash Deduplication
        if (ctx->config.transform_type == TRANSFORM_DISCRETE_VECTOR) {
            int warps_needed = (int)total_cand;
            int grid_size = (warps_needed + 7) / 8;
            cudaError_t kerr = cudaSuccess;
            if (d <= 32) {
                kerr = launch_vector_eval_loss<32>(
                    params.loss_mode, grid_size, block_size, ctx->stream,
                    ctx->d_frontier_vec[in_buf], ctx->d_frontier_action[in_buf], ctx->d_env_cur_B[in_buf],
                    ctx->d_cand_sort_keys, ctx->d_cand_indices, ctx->d_solve_flags, ctx->d_winner,
                    ctx->d_best_defects, ctx->d_controller_state, params, cur_B_bound, depth);
            } else if (d <= 64) {
                kerr = launch_vector_eval_loss<64>(
                    params.loss_mode, grid_size, block_size, ctx->stream,
                    ctx->d_frontier_vec[in_buf], ctx->d_frontier_action[in_buf], ctx->d_env_cur_B[in_buf],
                    ctx->d_cand_sort_keys, ctx->d_cand_indices, ctx->d_solve_flags, ctx->d_winner,
                    ctx->d_best_defects, ctx->d_controller_state, params, cur_B_bound, depth);
            } else {
                kerr = launch_vector_eval_loss<MAX_VEC_DIM>(
                    params.loss_mode, grid_size, block_size, ctx->stream,
                    ctx->d_frontier_vec[in_buf], ctx->d_frontier_action[in_buf], ctx->d_env_cur_B[in_buf],
                    ctx->d_cand_sort_keys, ctx->d_cand_indices, ctx->d_solve_flags, ctx->d_winner,
                    ctx->d_best_defects, ctx->d_controller_state, params, cur_B_bound, depth);
            }
            CHECK_CUDA_INT(kerr);
        } else if (d == 8 || d == 16) {
            size_t total_threads = total_cand * (size_t)d;
            int grid_size = (int)((total_threads + (size_t)block_size - 1) / (size_t)block_size);
            size_t smem_bytes = ((size_t)K * (size_t)d * (size_t)d * sizeof(float) <= 32768)
                ? ((size_t)K * (size_t)d * (size_t)d * sizeof(float))
                : 0;
            bool is_conj = (ctx->config.transform_type == TRANSFORM_CONJUGACY_PAIR);
            cudaError_t kerr = cudaSuccess;

            if (d == 8) {
                if (is_conj && ctx->has_b) {
                    kerr = launch_small_matrix_eval_loss<8, true, true>(
                        params.loss_mode, grid_size, block_size, smem_bytes, ctx->stream,
                        ctx->d_frontier_a[in_buf], ctx->d_frontier_b[in_buf],
                        ctx->d_frontier_action[in_buf], ctx->d_env_cur_B[in_buf],
                        ctx->d_cand_sort_keys, ctx->d_cand_indices, ctx->d_solve_flags,
                        ctx->d_winner, ctx->d_best_defects, ctx->d_controller_state, params, cur_B_bound, depth);
                } else if (is_conj) {
                    kerr = launch_small_matrix_eval_loss<8, true, false>(
                        params.loss_mode, grid_size, block_size, smem_bytes, ctx->stream,
                        ctx->d_frontier_a[in_buf], nullptr,
                        ctx->d_frontier_action[in_buf], ctx->d_env_cur_B[in_buf],
                        ctx->d_cand_sort_keys, ctx->d_cand_indices, ctx->d_solve_flags,
                        ctx->d_winner, ctx->d_best_defects, ctx->d_controller_state, params, cur_B_bound, depth);
                } else {
                    kerr = launch_small_matrix_eval_loss<8, false, false>(
                        params.loss_mode, grid_size, block_size, smem_bytes, ctx->stream,
                        ctx->d_frontier_a[in_buf], nullptr,
                        ctx->d_frontier_action[in_buf], ctx->d_env_cur_B[in_buf],
                        ctx->d_cand_sort_keys, ctx->d_cand_indices, ctx->d_solve_flags,
                        ctx->d_winner, ctx->d_best_defects, ctx->d_controller_state, params, cur_B_bound, depth);
                }
            } else {
                if (is_conj && ctx->has_b) {
                    kerr = launch_small_matrix_eval_loss<16, true, true>(
                        params.loss_mode, grid_size, block_size, smem_bytes, ctx->stream,
                        ctx->d_frontier_a[in_buf], ctx->d_frontier_b[in_buf],
                        ctx->d_frontier_action[in_buf], ctx->d_env_cur_B[in_buf],
                        ctx->d_cand_sort_keys, ctx->d_cand_indices, ctx->d_solve_flags,
                        ctx->d_winner, ctx->d_best_defects, ctx->d_controller_state, params, cur_B_bound, depth);
                } else if (is_conj) {
                    kerr = launch_small_matrix_eval_loss<16, true, false>(
                        params.loss_mode, grid_size, block_size, smem_bytes, ctx->stream,
                        ctx->d_frontier_a[in_buf], nullptr,
                        ctx->d_frontier_action[in_buf], ctx->d_env_cur_B[in_buf],
                        ctx->d_cand_sort_keys, ctx->d_cand_indices, ctx->d_solve_flags,
                        ctx->d_winner, ctx->d_best_defects, ctx->d_controller_state, params, cur_B_bound, depth);
                } else {
                    kerr = launch_small_matrix_eval_loss<16, false, false>(
                        params.loss_mode, grid_size, block_size, smem_bytes, ctx->stream,
                        ctx->d_frontier_a[in_buf], nullptr,
                        ctx->d_frontier_action[in_buf], ctx->d_env_cur_B[in_buf],
                        ctx->d_cand_sort_keys, ctx->d_cand_indices, ctx->d_solve_flags,
                        ctx->d_winner, ctx->d_best_defects, ctx->d_controller_state, params, cur_B_bound, depth);
                }
            }
            CHECK_CUDA_INT(kerr);
        } else {
            // Path 3: General Dense Matrix (arbitrary d <= 64) via batched cuBLAS
            // AoS row-major [E][B][d][d]: for each (e, k) multiply G_k * A_b (or G_k * A_b * G_k^-1)
            const size_t mat_elems = (size_t)d * (size_t)d;
            bool is_conj = (ctx->config.transform_type == TRANSFORM_CONJUGACY_PAIR);

            for (int e = 0; e < E; e++) {
                const float* front_a_e = ctx->d_frontier_a[in_buf] + (size_t)e * (size_t)B * mat_elems;
                float* out_a_e = ctx->d_gemm_out_a + (size_t)e * (size_t)K * (size_t)cur_B_bound * mat_elems;
                for (int k = 1; k < K; k++) {
                    const float* gk = ctx->d_stacked_gens + (size_t)k * mat_elems;
                    float* final_ek = out_a_e + (size_t)k * (size_t)cur_B_bound * mat_elems;
                    float* dst_ek = is_conj ? ctx->d_gemm_tmp : final_ek;
                    CHECK_CUBLAS_INT(cublasSgemmStridedBatched(
                        ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        d, d, d,
                        &alpha,
                        front_a_e, d, (long long)mat_elems,
                        gk, d, 0LL,
                        &beta,
                        dst_ek, d, (long long)mat_elems,
                        cur_B_bound));
                    if (is_conj) {
                        int inv_idx = ctx->h_inv_table[k];
                        const float* ginv = (ctx->d_gen_invs != nullptr)
                            ? (ctx->d_gen_invs + (size_t)k * mat_elems)
                            : ((inv_idx >= 0 && inv_idx < K && inv_idx != NO_INVERSE)
                                ? (ctx->d_stacked_gens + (size_t)inv_idx * mat_elems)
                                : nullptr);
                        if (ginv != nullptr) {
                            CHECK_CUBLAS_INT(cublasSgemmStridedBatched(
                                ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                d, d, d,
                                &alpha,
                                ginv, d, 0LL,
                                dst_ek, d, (long long)mat_elems,
                                &beta,
                                final_ek, d, (long long)mat_elems,
                                cur_B_bound));
                        }
                    }
                }
                if (ctx->has_b) {
                    const float* front_b_e = ctx->d_frontier_b[in_buf] + (size_t)e * (size_t)B * mat_elems;
                    float* out_b_e = ctx->d_gemm_out_b + (size_t)e * (size_t)K * (size_t)cur_B_bound * mat_elems;
                    for (int k = 1; k < K; k++) {
                        const float* gk = ctx->d_stacked_gens + (size_t)k * mat_elems;
                        float* final_ek = out_b_e + (size_t)k * (size_t)cur_B_bound * mat_elems;
                        float* dst_ek = is_conj ? ctx->d_gemm_tmp : final_ek;
                        CHECK_CUBLAS_INT(cublasSgemmStridedBatched(
                            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            d, d, d,
                            &alpha,
                            front_b_e, d, (long long)mat_elems,
                            gk, d, 0LL,
                            &beta,
                            dst_ek, d, (long long)mat_elems,
                            cur_B_bound));
                        if (is_conj) {
                            int inv_idx = ctx->h_inv_table[k];
                            const float* ginv = (ctx->d_gen_invs != nullptr)
                                ? (ctx->d_gen_invs + (size_t)k * mat_elems)
                                : ((inv_idx >= 0 && inv_idx < K && inv_idx != NO_INVERSE)
                                    ? (ctx->d_stacked_gens + (size_t)inv_idx * mat_elems)
                                    : nullptr);
                            if (ginv != nullptr) {
                                CHECK_CUBLAS_INT(cublasSgemmStridedBatched(
                                    ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                    d, d, d,
                                    &alpha,
                                    ginv, d, 0LL,
                                    dst_ek, d, (long long)mat_elems,
                                    &beta,
                                    final_ek, d, (long long)mat_elems,
                                    cur_B_bound));
                            }
                        }
                    }
                }
            }

            int grid_size = (int)((total_cand + 7) / 8);
            general_matrix_eval_kernel<<<grid_size, block_size, 0, ctx->stream>>>(
                ctx->d_gemm_out_a, ctx->d_gemm_out_b,
                ctx->d_frontier_action[in_buf], ctx->d_env_cur_B[in_buf],
                ctx->d_cand_sort_keys, ctx->d_cand_indices, ctx->d_solve_flags,
                ctx->d_winner, ctx->d_best_defects, ctx->d_controller_state,
                params, cur_B_bound, depth);
            CHECK_CUDA_INT(cudaGetLastError());
        }

        // 3. RadixSort (bits [16..64): full 32-bit float defect + 16-bit randomized tie-breaker)
        if (E <= 16) {
            for (int e = 0; e < E; e++) {
                size_t off = (size_t)e * (size_t)cands_per_env;
                CHECK_CUDA_INT(cub::DeviceRadixSort::SortPairs(
                    ctx->d_temp_storage, ctx->temp_storage_bytes,
                    ctx->d_cand_sort_keys + off, ctx->d_sorted_sort_keys + off,
                    ctx->d_cand_indices + off, ctx->d_sorted_indices + off,
                    cands_per_env, 16, 64, ctx->stream));
            }
        } else {
            set_segment_offsets_kernel<<<1, 128, 0, ctx->stream>>>(ctx->d_segment_offsets, E, cands_per_env);
            CHECK_CUDA_INT(cudaGetLastError());
            CHECK_CUDA_INT(cub::DeviceSegmentedRadixSort::SortPairs(
                ctx->d_temp_storage, ctx->temp_storage_bytes,
                ctx->d_cand_sort_keys, ctx->d_sorted_sort_keys,
                ctx->d_cand_indices, ctx->d_sorted_indices,
                (int)total_cand, E,
                ctx->d_segment_offsets, ctx->d_segment_offsets + 1,
                16, 64, ctx->stream));
        }

        int next_B = (cands_per_env < B) ? cands_per_env : B;

        // 4. On-Chip Variance & Epoch Stratum Controller
        fused_variance_controller_kernel<<<E, 256, 0, ctx->stream>>>(
            ctx->d_sorted_sort_keys,
            next_B, cands_per_env, depth, ctx->archive_capacity,
            ctx->d_archive_count, ctx->d_solve_flags, ctx->d_best_defects,
            ctx->d_env_cur_B[out_buf], ctx->d_winner, ctx->d_controller_state,
            E, ctx->config.archive_ratio, ctx->config.stagnation_limit);
        CHECK_CUDA_INT(cudaGetLastError());

        // 5. Gather + Recompute Winning Frontier Directly Into Tape & Out Buffer
        size_t tape_offset = (size_t)depth * (size_t)E * (size_t)B;
        if (ctx->config.transform_type == TRANSFORM_DISCRETE_VECTOR) {
            dim3 gather_grid(E, (next_B + 7) / 8, 1);
            gather_reseed_vector_kernel<<<gather_grid, block_size, 0, ctx->stream>>>(
                ctx->d_frontier_vec[in_buf], ctx->d_sorted_sort_keys, ctx->d_sorted_indices,
                ctx->d_frontier_vec[out_buf], ctx->d_frontier_action[out_buf],
                ctx->d_parent_tape + tape_offset, ctx->d_action_tape + tape_offset, ctx->d_jump_depth + tape_offset,
                ctx->d_archive_vec, ctx->d_archive_depth, ctx->d_archive_action, ctx->d_archive_parent,
                ctx->d_solve_flags, ctx->d_controller_state, params, cands_per_env, next_B);
            CHECK_CUDA_INT(cudaGetLastError());
        } else if (d == 8 || d == 16) {
            int cands_per_block = block_size / d;
            dim3 gather_grid(E, (next_B + cands_per_block - 1) / cands_per_block, 1);
            bool is_conj = (ctx->config.transform_type == TRANSFORM_CONJUGACY_PAIR);
            if (d == 8) {
                if (is_conj && ctx->has_b) {
                    gather_reseed_small_matrix_kernel<8, true, true><<<gather_grid, block_size, 0, ctx->stream>>>(
                        ctx->d_frontier_a[in_buf], ctx->d_frontier_b[in_buf], ctx->d_sorted_indices,
                        ctx->d_frontier_a[out_buf], ctx->d_frontier_b[out_buf], ctx->d_frontier_action[out_buf],
                        ctx->d_parent_tape + tape_offset, ctx->d_action_tape + tape_offset, ctx->d_jump_depth + tape_offset,
                        ctx->d_archive_a, ctx->d_archive_b, ctx->d_archive_depth, ctx->d_archive_action, ctx->d_archive_parent,
                        ctx->d_solve_flags, ctx->d_controller_state, params, cands_per_env, next_B);
                } else if (is_conj) {
                    gather_reseed_small_matrix_kernel<8, true, false><<<gather_grid, block_size, 0, ctx->stream>>>(
                        ctx->d_frontier_a[in_buf], nullptr, ctx->d_sorted_indices,
                        ctx->d_frontier_a[out_buf], nullptr, ctx->d_frontier_action[out_buf],
                        ctx->d_parent_tape + tape_offset, ctx->d_action_tape + tape_offset, ctx->d_jump_depth + tape_offset,
                        ctx->d_archive_a, nullptr, ctx->d_archive_depth, ctx->d_archive_action, ctx->d_archive_parent,
                        ctx->d_solve_flags, ctx->d_controller_state, params, cands_per_env, next_B);
                } else {
                    gather_reseed_small_matrix_kernel<8, false, false><<<gather_grid, block_size, 0, ctx->stream>>>(
                        ctx->d_frontier_a[in_buf], nullptr, ctx->d_sorted_indices,
                        ctx->d_frontier_a[out_buf], nullptr, ctx->d_frontier_action[out_buf],
                        ctx->d_parent_tape + tape_offset, ctx->d_action_tape + tape_offset, ctx->d_jump_depth + tape_offset,
                        ctx->d_archive_a, nullptr, ctx->d_archive_depth, ctx->d_archive_action, ctx->d_archive_parent,
                        ctx->d_solve_flags, ctx->d_controller_state, params, cands_per_env, next_B);
                }
            } else {
                if (is_conj && ctx->has_b) {
                    gather_reseed_small_matrix_kernel<16, true, true><<<gather_grid, block_size, 0, ctx->stream>>>(
                        ctx->d_frontier_a[in_buf], ctx->d_frontier_b[in_buf], ctx->d_sorted_indices,
                        ctx->d_frontier_a[out_buf], ctx->d_frontier_b[out_buf], ctx->d_frontier_action[out_buf],
                        ctx->d_parent_tape + tape_offset, ctx->d_action_tape + tape_offset, ctx->d_jump_depth + tape_offset,
                        ctx->d_archive_a, ctx->d_archive_b, ctx->d_archive_depth, ctx->d_archive_action, ctx->d_archive_parent,
                        ctx->d_solve_flags, ctx->d_controller_state, params, cands_per_env, next_B);
                } else if (is_conj) {
                    gather_reseed_small_matrix_kernel<16, true, false><<<gather_grid, block_size, 0, ctx->stream>>>(
                        ctx->d_frontier_a[in_buf], nullptr, ctx->d_sorted_indices,
                        ctx->d_frontier_a[out_buf], nullptr, ctx->d_frontier_action[out_buf],
                        ctx->d_parent_tape + tape_offset, ctx->d_action_tape + tape_offset, ctx->d_jump_depth + tape_offset,
                        ctx->d_archive_a, nullptr, ctx->d_archive_depth, ctx->d_archive_action, ctx->d_archive_parent,
                        ctx->d_solve_flags, ctx->d_controller_state, params, cands_per_env, next_B);
                } else {
                    gather_reseed_small_matrix_kernel<16, false, false><<<gather_grid, block_size, 0, ctx->stream>>>(
                        ctx->d_frontier_a[in_buf], nullptr, ctx->d_sorted_indices,
                        ctx->d_frontier_a[out_buf], nullptr, ctx->d_frontier_action[out_buf],
                        ctx->d_parent_tape + tape_offset, ctx->d_action_tape + tape_offset, ctx->d_jump_depth + tape_offset,
                        ctx->d_archive_a, nullptr, ctx->d_archive_depth, ctx->d_archive_action, ctx->d_archive_parent,
                        ctx->d_solve_flags, ctx->d_controller_state, params, cands_per_env, next_B);
                }
            }
            CHECK_CUDA_INT(cudaGetLastError());
        } else {
            dim3 gather_grid(E, (next_B + 7) / 8, 1);
            gather_reseed_general_matrix_kernel<<<gather_grid, block_size, 0, ctx->stream>>>(
                ctx->d_gemm_out_a, ctx->d_gemm_out_b, ctx->d_sorted_indices,
                ctx->d_frontier_a[out_buf], ctx->d_frontier_b[out_buf], ctx->d_frontier_action[out_buf],
                ctx->d_parent_tape + tape_offset, ctx->d_action_tape + tape_offset, ctx->d_jump_depth + tape_offset,
                ctx->d_archive_a, ctx->d_archive_b, ctx->d_archive_depth, ctx->d_archive_action, ctx->d_archive_parent,
                ctx->d_solve_flags, ctx->d_controller_state, params, cur_B_bound, cands_per_env, next_B);
            CHECK_CUDA_INT(cudaGetLastError());
        }

        // 6. Dedicated Post-Gather Milestone Archival (Zero Race, Physical Depth = depth + 1)
        archive_milestones_kernel<<<E, 64, 0, ctx->stream>>>(
            ctx->d_frontier_vec[out_buf], ctx->d_frontier_a[out_buf], ctx->d_frontier_b[out_buf],
            ctx->d_frontier_action[out_buf], ctx->d_parent_tape + tape_offset, ctx->d_sorted_sort_keys,
            ctx->d_archive_vec, ctx->d_archive_a, ctx->d_archive_b,
            ctx->d_archive_depth, ctx->d_archive_action, ctx->d_archive_defect, ctx->d_archive_parent,
            ctx->d_archive_count, ctx->d_solve_flags, ctx->d_controller_state,
            params, cands_per_env, depth + 1);
        CHECK_CUDA_INT(cudaGetLastError());

        // 7. Lagged Asynchronous Status Copy & Event Ring Polling (bounded <= 3 depths lag)
        int slot = depth & (EVENT_RING_SIZE - 1);
        CHECK_CUDA_INT(cudaMemcpyAsync(ctx->h_status_ring[slot], ctx->d_winner, sizeof(DeviceWinnerState), cudaMemcpyDeviceToHost, ctx->stream));
        CHECK_CUDA_INT(cudaEventRecord(ctx->depth_events[slot], ctx->stream));

        while (synced_depth < depth) {
            int next_sync = synced_depth + 1;
            int next_slot = next_sync & (EVENT_RING_SIZE - 1);
            bool must_wait = (depth - synced_depth) >= (EVENT_RING_SIZE - 1);
            cudaError_t q = must_wait
                ? cudaEventSynchronize(ctx->depth_events[next_slot])
                : cudaEventQuery(ctx->depth_events[next_slot]);
            if (q == cudaErrorNotReady) {
                break;
            }
            if (q != cudaSuccess) {
                CHECK_CUDA_INT(q);
            }
            synced_depth = next_sync;
            const DeviceWinnerState* st = ctx->h_status_ring[next_slot];
            if (st->any_horizon_extended && search_depth < extended_limit) {
                search_depth = extended_limit;
            }
            if (st->any_solved) {
                solved = 1;
                break;
            }
        }
        if (solved) break;

        clock_gettime(CLOCK_MONOTONIC, &t_now);
        double elapsed = (t_now.tv_sec - t_start.tv_sec) + (t_now.tv_nsec - t_start.tv_nsec) * 1e-9;
        if (elapsed >= (double)timeout_sec) {
            break;
        }

        // Swap ping-pong buffers
        int tmp = in_buf;
        in_buf = out_buf;
        out_buf = tmp;
        cur_B_bound = next_B;
    }

    // 8. Final Stream Synchronization & Winner Readback
    CHECK_CUDA_INT(cudaStreamSynchronize(ctx->stream));

    DeviceWinnerState final_winner{};
    CHECK_CUDA_INT(cudaMemcpy(&final_winner, ctx->d_winner, sizeof(DeviceWinnerState), cudaMemcpyDeviceToHost));
    CHECK_CUDA_INT(cudaMemcpy(ctx->h_pinned_controller_state, ctx->d_controller_state, (size_t)E * sizeof(GpuControllerState), cudaMemcpyDeviceToHost));
    CHECK_CUDA_INT(cudaMemcpy(ctx->h_pinned_best_defects, ctx->d_best_defects, (size_t)E * sizeof(float), cudaMemcpyDeviceToHost));

    // Advance base_epoch beyond highest epoch used by any env for future re-entrant calls
    unsigned int max_epoch = ctx->base_epoch;
    for (int e = 0; e < E; e++) {
        if (ctx->h_pinned_controller_state[e].hash_epoch > max_epoch) {
            max_epoch = ctx->h_pinned_controller_state[e].hash_epoch;
        }
    }
    ctx->base_epoch = max_epoch + 1u;

    solved = final_winner.any_solved ? 1 : 0;
    int winning_env = (solved && final_winner.winning_env >= 0 && final_winner.winning_env < E)
        ? final_winner.winning_env
        : 0;
    int final_depth = (last_enqueued_depth >= 0) ? (last_enqueued_depth + 1) : 0;
    long long total_nodes = (last_enqueued_depth >= 0) ? cumulative_nodes[last_enqueued_depth] : 0;

    if (solved && final_winner.winning_depth >= 0 && final_winner.winning_depth <= last_enqueued_depth) {
        total_nodes = cumulative_nodes[final_winner.winning_depth];
    }

    if (solved && final_winner.winning_depth >= 0) {
        int win_cand = final_winner.winning_idx;
        int win_depth = final_winner.winning_depth;
        int win_parent = win_cand / K;
        int win_action = win_cand % K;

        if (win_depth > 0) {
            size_t tape_copy_sz = (size_t)win_depth * (size_t)E * (size_t)B * sizeof(int);
            CHECK_CUDA_INT(cudaMemcpy(ctx->h_parent_tape, ctx->d_parent_tape, tape_copy_sz, cudaMemcpyDeviceToHost));
            CHECK_CUDA_INT(cudaMemcpy(ctx->h_action_tape, ctx->d_action_tape, tape_copy_sz, cudaMemcpyDeviceToHost));
            CHECK_CUDA_INT(cudaMemcpy(ctx->h_jump_depth, ctx->d_jump_depth, tape_copy_sz, cudaMemcpyDeviceToHost));
        }

        int word_len = reconstruct_tape_word(
            ctx->h_parent_tape, ctx->h_action_tape, ctx->h_jump_depth,
            E, B, win_depth, win_parent, winning_env,
            win_action, true, out_word, out_word_capacity);
        if (out_stats) out_stats->winning_word_len = word_len;
    } else if (final_depth > 0) {
        // Pick best environment for attractor word
        float best_e_defect = 1e9f;
        for (int e = 0; e < E; e++) {
            if (ctx->h_pinned_best_defects[e] < best_e_defect) {
                best_e_defect = ctx->h_pinned_best_defects[e];
                winning_env = e;
            }
        }
        size_t tape_copy_sz = (size_t)final_depth * (size_t)E * (size_t)B * sizeof(int);
        CHECK_CUDA_INT(cudaMemcpy(ctx->h_parent_tape, ctx->d_parent_tape, tape_copy_sz, cudaMemcpyDeviceToHost));
        CHECK_CUDA_INT(cudaMemcpy(ctx->h_action_tape, ctx->d_action_tape, tape_copy_sz, cudaMemcpyDeviceToHost));
        CHECK_CUDA_INT(cudaMemcpy(ctx->h_jump_depth, ctx->d_jump_depth, tape_copy_sz, cudaMemcpyDeviceToHost));

        int word_len = reconstruct_tape_word(
            ctx->h_parent_tape, ctx->h_action_tape, ctx->h_jump_depth,
            E, B, final_depth, 0, winning_env,
            0, false, out_word, out_word_capacity);
        if (out_stats) out_stats->winning_word_len = word_len;
    } else if (out_stats) {
        out_stats->winning_word_len = 0;
    }

    float global_best_defect = 1e9f;
    for (int e = 0; e < E; e++) {
        if (ctx->h_pinned_best_defects[e] < global_best_defect) {
            global_best_defect = ctx->h_pinned_best_defects[e];
        }
        if (ctx->h_pinned_controller_state[e].best_defect < global_best_defect) {
            global_best_defect = ctx->h_pinned_controller_state[e].best_defect;
        }
    }
    if (solved && final_winner.winning_defect <= ctx->solve_threshold) {
        global_best_defect = final_winner.winning_defect;
    }

    clock_gettime(CLOCK_MONOTONIC, &t_now);
    double total_sec = (t_now.tv_sec - t_start.tv_sec) + (t_now.tv_nsec - t_start.tv_nsec) * 1e-9;
    if (total_sec < 1e-6) total_sec = 1e-6;

    if (out_stats) {
        out_stats->depth_reached = (solved && final_winner.winning_depth >= 0)
            ? (final_winner.winning_depth + 1)
            : final_depth;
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
        int any_ext = final_winner.any_horizon_extended ? 1 : 0;
        float min_var = 1e9f;
        for (int e = 0; e < E; e++) {
            total_plateau_steps += ctx->h_pinned_controller_state[e].plateau_steps;
            total_reseeds += ctx->h_pinned_controller_state[e].total_reseeds;
            total_stratum_flushes += ctx->h_pinned_controller_state[e].stratum_flushes;
            if (ctx->h_pinned_controller_state[e].horizon_extended) any_ext = 1;
            if (ctx->h_pinned_controller_state[e].min_var < min_var) {
                min_var = ctx->h_pinned_controller_state[e].min_var;
            }
        }
        out_stats->plateau_detected_steps = total_plateau_steps;
        out_stats->plateau_min_variance = (min_var < 1e8f) ? min_var : 0.0f;
        out_stats->adaptive_reseed_count = total_reseeds;
        out_stats->horizon_extended = any_ext;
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
    size_t max_hash_budget = free_bytes / 4;
    size_t two_gb = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    if (max_hash_budget > two_gb) max_hash_budget = two_gb;
    if (target_vram <= max_hash_budget + (64ULL * 1024ULL * 1024ULL)) {
        *out_num_envs = 1;
        *out_beam_width = 16384;
        return 0;
    }
    size_t avail_vram = target_vram - max_hash_budget;

    int d = config->dim;
    int K = config->num_generators;
    bool is_vec = (config->transform_type == TRANSFORM_DISCRETE_VECTOR);

    int tape_depth = (int)(max_depth * 1.5f) + 16;
    if (tape_depth < 64) tape_depth = 64;

    bool has_b = false;
    if (config->transform_type == TRANSFORM_CONJUGACY_PAIR && config->init_b != nullptr) {
        for (int i = 0; i < d * d; i++) {
            if (fabsf(config->init_b[i]) > 1e-6f) {
                has_b = true;
                break;
            }
        }
    }

    int B = 65536;
    size_t state_bytes = is_vec ? (size_t)d : ((size_t)d * (size_t)d * sizeof(float));
    size_t frontier_mult = (!is_vec && has_b) ? 4ULL : 2ULL;
    size_t gemm_mult = 0ULL;
    if (!is_vec && d != 8 && d != 16) {
        gemm_mult = (has_b ? 2ULL : 1ULL) + (config->transform_type == TRANSFORM_CONJUGACY_PAIR ? 1ULL : 0ULL);
    }
    size_t arch_mult = (!is_vec && has_b) ? 2ULL : 1ULL;

    // Sort buffers + CUB temp (~36 bytes per candidate) + tape (12 bytes * tape_depth)
    auto calc_env_bytes = [&](int beam) {
        return (size_t)beam * (frontier_mult * state_bytes + (size_t)K * gemm_mult * state_bytes + (size_t)K * 36ULL + (size_t)tape_depth * 12ULL)
             + (size_t)ARCHIVE_CAPACITY * arch_mult * state_bytes;
    };

    size_t bytes_per_env = calc_env_bytes(B);
    int E = (int)(avail_vram / (bytes_per_env > 0 ? bytes_per_env : 1));
    if (!is_vec && E < 1) {
        B = 32768;
        bytes_per_env = calc_env_bytes(B);
        E = (int)(avail_vram / (bytes_per_env > 0 ? bytes_per_env : 1));
    }
    if (E < 1) E = 1;
    int max_envs = is_vec ? 64 : 16;
    if (E > max_envs) E = max_envs;

    clamp_tape_scale(free_bytes, tape_depth, E, B);
    *out_num_envs = E;
    *out_beam_width = B;
    return 0;
}

// ---------------------------------------------------------------------------
// Cleanup Implementation
// ---------------------------------------------------------------------------
void serrex_cuda_swarm_destroy(CudaSwarmContext* ctx) {
    if (!ctx) return;

    if (ctx->d_target_mask) cudaFree(ctx->d_target_mask);
    if (ctx->d_proj) cudaFree(ctx->d_proj);
    if (ctx->d_inv_table) cudaFree(ctx->d_inv_table);
    if (ctx->d_idempotent) cudaFree(ctx->d_idempotent);
    if (ctx->d_env_salts) cudaFree(ctx->d_env_salts);
    if (ctx->d_stacked_gens) cudaFree(ctx->d_stacked_gens);
    if (ctx->d_gen_invs) cudaFree(ctx->d_gen_invs);
    if (ctx->d_init_a) cudaFree(ctx->d_init_a);
    if (ctx->d_init_b) cudaFree(ctx->d_init_b);
    if (ctx->d_init_vec_u8) cudaFree(ctx->d_init_vec_u8);

    for (int i = 0; i < 2; i++) {
        if (ctx->d_frontier_a[i]) cudaFree(ctx->d_frontier_a[i]);
        if (ctx->d_frontier_b[i]) cudaFree(ctx->d_frontier_b[i]);
        if (ctx->d_frontier_vec[i]) cudaFree(ctx->d_frontier_vec[i]);
        if (ctx->d_frontier_action[i]) cudaFree(ctx->d_frontier_action[i]);
        if (ctx->d_env_cur_B[i]) cudaFree(ctx->d_env_cur_B[i]);
    }

    if (ctx->d_gen_vecs_u8) cudaFree(ctx->d_gen_vecs_u8);
    if (ctx->d_target_vec_u8) cudaFree(ctx->d_target_vec_u8);
    if (ctx->d_archive_vec) cudaFree(ctx->d_archive_vec);

    if (ctx->d_gemm_out_a) cudaFree(ctx->d_gemm_out_a);
    if (ctx->d_gemm_out_b) cudaFree(ctx->d_gemm_out_b);
    if (ctx->d_gemm_tmp) cudaFree(ctx->d_gemm_tmp);

    if (ctx->d_segment_offsets) cudaFree(ctx->d_segment_offsets);
    if (ctx->d_cand_sort_keys) cudaFree(ctx->d_cand_sort_keys);
    if (ctx->d_sorted_sort_keys) cudaFree(ctx->d_sorted_sort_keys);
    if (ctx->d_cand_indices) cudaFree(ctx->d_cand_indices);
    if (ctx->d_sorted_indices) cudaFree(ctx->d_sorted_indices);
    if (ctx->d_temp_storage) cudaFree(ctx->d_temp_storage);
    if (ctx->d_hash_table) cudaFree(ctx->d_hash_table);

    if (ctx->d_controller_state) cudaFree(ctx->d_controller_state);
    if (ctx->h_pinned_controller_state) cudaFreeHost(ctx->h_pinned_controller_state);

    if (ctx->d_archive_a) cudaFree(ctx->d_archive_a);
    if (ctx->d_archive_b) cudaFree(ctx->d_archive_b);
    if (ctx->d_archive_depth) cudaFree(ctx->d_archive_depth);
    if (ctx->d_archive_action) cudaFree(ctx->d_archive_action);
    if (ctx->d_archive_defect) cudaFree(ctx->d_archive_defect);
    if (ctx->d_archive_parent) cudaFree(ctx->d_archive_parent);
    if (ctx->d_archive_count) cudaFree(ctx->d_archive_count);

    if (ctx->d_solve_flags) cudaFree(ctx->d_solve_flags);
    if (ctx->d_best_defects) cudaFree(ctx->d_best_defects);
    if (ctx->h_pinned_best_defects) cudaFreeHost(ctx->h_pinned_best_defects);
    if (ctx->d_winner) cudaFree(ctx->d_winner);
    for (int i = 0; i < EVENT_RING_SIZE; i++) {
        if (ctx->h_status_ring[i]) cudaFreeHost(ctx->h_status_ring[i]);
        if (ctx->depth_events[i]) cudaEventDestroy(ctx->depth_events[i]);
    }

    if (ctx->d_parent_tape) cudaFree(ctx->d_parent_tape);
    if (ctx->d_action_tape) cudaFree(ctx->d_action_tape);
    if (ctx->d_jump_depth) cudaFree(ctx->d_jump_depth);
    if (ctx->h_parent_tape) free(ctx->h_parent_tape);
    if (ctx->h_action_tape) free(ctx->h_action_tape);
    if (ctx->h_jump_depth) free(ctx->h_jump_depth);

    if (ctx->cublas) cublasDestroy(ctx->cublas);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    free(ctx);
}
