#ifndef NOYER_VEC_H
#define NOYER_VEC_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NoyerVec NoyerVec;

// Creates a multi-environment vectorized instance running num_envs parallel C instances
NoyerVec* noyer_vec_create(int num_envs, const char* bin_path, int num_threads);

// Extended creator supporting Go-Explore stepping-stone archive configuration
NoyerVec* noyer_vec_create_ex(
    int num_envs,
    const char* bin_path,
    int num_threads,
    bool enable_archive,
    float archive_reset_prob
);

// Resets all environments
void noyer_vec_reset(NoyerVec* vec);

// Steps all environments with input actions, returns 1 if ANY environment solved the problem
int noyer_vec_step(NoyerVec* vec);

// Destroys the vector environment and frees all buffers
void noyer_vec_destroy(NoyerVec* vec);

// Buffer accessors for ctypes zero-copy binding
float* noyer_vec_get_obs(NoyerVec* vec);
float* noyer_vec_get_actions(NoyerVec* vec);
float* noyer_vec_get_rewards(NoyerVec* vec);
float* noyer_vec_get_terminals(NoyerVec* vec);
uint8_t* noyer_vec_get_wins(NoyerVec* vec);
uint8_t* noyer_vec_get_win_tapes(NoyerVec* vec);
int* noyer_vec_get_win_tape_lens(NoyerVec* vec);
int noyer_vec_get_obs_size(NoyerVec* vec);
int noyer_vec_get_dim(NoyerVec* vec);
int noyer_vec_get_num_envs(NoyerVec* vec);
float noyer_vec_get_min_loss(NoyerVec* vec);
float noyer_vec_get_avg_loss(NoyerVec* vec);

// Go-Explore archive accessors
int noyer_vec_get_archive_cells(NoyerVec* vec);
float noyer_vec_get_archive_min_loss(NoyerVec* vec);
int noyer_vec_get_max_tape_len(NoyerVec* vec);

// Discrete local attractor check and cell penalization
int noyer_vec_check_local_attractor(
    NoyerVec* vec,
    float* out_mat_a,
    float* out_mat_b,
    float* out_loss,
    float* out_min_neighbor_loss,
    uint8_t* out_tape,
    int* out_tape_len,
    int* out_bin_idx
);

void noyer_vec_penalize_attractor(NoyerVec* vec, int bin_idx, int penalty);
void noyer_vec_set_scaffolding_ratio(NoyerVec* vec, float ratio);
void noyer_vec_set_geo_weight(NoyerVec* vec, float weight);

#ifdef __cplusplus
}
#endif

#endif // NOYER_VEC_H
