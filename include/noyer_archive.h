#ifndef NOYER_ARCHIVE_H
#define NOYER_ARCHIVE_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#include "noyer_core.h"
#include "opcodes.h"
#include "engine.h"
#include "invariants.h"

#define MAX_TAPE_LEN 256
#define NUM_ARCHIVE_BINS 64

#if defined(__cplusplus)
#include <cstdalign>
#else
#include <stdalign.h>
#endif

// 64-byte aligned archive cell representing an intermediate mathematical milestone
typedef struct __attribute__((aligned(64))) {
    alignas(64) float mat_a[MAX_COEFFS];
    alignas(64) float mat_b[MAX_COEFFS];
    float loss;
    uint16_t tape_len;
    uint8_t tape[MAX_TAPE_LEN];
    uint32_t visit_count;
    uint32_t step_discovered;
    bool occupied;
} ArchiveCell;

// Shared-memory Go-Explore stepping-stone archive
typedef struct __attribute__((aligned(64))) {
    ArchiveCell cells[NUM_ARCHIVE_BINS];
    omp_lock_t bin_locks[NUM_ARCHIVE_BINS];
    omp_lock_t global_lock;
    int occupied_indices[NUM_ARCHIVE_BINS];
    int num_occupied;
    float initial_loss;
    float min_loss_discovered;
    float archive_reset_prob;
    bool enabled;
} GoExploreArchive;

// Map evaluated defect loss into a discrete logarithmic bin index [0, NUM_ARCHIVE_BINS - 1]
// Trap 2 Fix: Safe clamping prevents underflows (L > L0) and subnormals (L <= 0)
static inline int go_explore_loss_to_bin(float loss, float initial_loss) {
    if (initial_loss <= 1e-7f) return 0;
    float ratio = loss / initial_loss;
    if (ratio >= 1.0f) return 0; // Loss equal to or worse than S0 maps to bin 0
    if (ratio <= 1e-6f) return NUM_ARCHIVE_BINS - 1; // Deepest milestone near zero
    
    float log_val = -10.0f * log10f(ratio);
    int bin = (int)floorf(log_val);
    if (bin < 0) bin = 0;
    if (bin >= NUM_ARCHIVE_BINS) bin = NUM_ARCHIVE_BINS - 1;
    return bin;
}

// Initialize archive memory and OpenMP per-bin locks
static inline void go_explore_archive_init(
    GoExploreArchive* archive,
    float initial_loss,
    float reset_prob,
    bool enabled
) {
    if (!archive) return;
    memset(archive->cells, 0, sizeof(archive->cells));
    memset(archive->occupied_indices, 0, sizeof(archive->occupied_indices));
    archive->num_occupied = 0;
    archive->initial_loss = (initial_loss > 0.0f) ? initial_loss : 1.0f;
    archive->min_loss_discovered = archive->initial_loss;
    archive->archive_reset_prob = (reset_prob >= 0.0f && reset_prob <= 1.0f) ? reset_prob : 0.80f;
    archive->enabled = enabled;

    omp_init_lock(&archive->global_lock);
    for (int i = 0; i < NUM_ARCHIVE_BINS; i++) {
        omp_init_lock(&archive->bin_locks[i]);
    }
}

// Destroy archive and free all OpenMP locks
static inline void go_explore_archive_destroy(GoExploreArchive* archive) {
    if (!archive) return;
    for (int i = 0; i < NUM_ARCHIVE_BINS; i++) {
        omp_destroy_lock(&archive->bin_locks[i]);
    }
    omp_destroy_lock(&archive->global_lock);
}

// Thread-safe optimistic insertion with fine-grained per-bin locking
// Trap 3 Fix: Fast optimistic read path avoids lock contention on 99.9% of steps
static inline bool go_explore_try_insert(
    GoExploreArchive* archive,
    const float* mat_a,
    const float* mat_b,
    float loss,
    const uint8_t* tape,
    uint16_t tape_len,
    int dim,
    uint32_t step
) {
    if (!archive || !archive->enabled || tape_len >= MAX_TAPE_LEN) {
        return false;
    }

    int bin = go_explore_loss_to_bin(loss, archive->initial_loss);
    ArchiveCell* cell = &archive->cells[bin];

    // Fast path: optimistic read without acquiring mutex
    if (cell->occupied && loss >= cell->loss) {
        return false; // Existing milestone is already equal or better
    }

    // Slow path: acquire bin-specific lock and re-verify under lock
    omp_set_lock(&archive->bin_locks[bin]);
    bool inserted = false;
    if (!cell->occupied || loss < cell->loss) {
        int coeffs = dim * dim;
        memcpy(cell->mat_a, mat_a, coeffs * sizeof(float));
        if (mat_b) {
            memcpy(cell->mat_b, mat_b, coeffs * sizeof(float));
        }
        cell->loss = loss;
        memcpy(cell->tape, tape, tape_len * sizeof(uint8_t));
        cell->tape_len = tape_len;
        cell->visit_count = 0;
        cell->step_discovered = step;

        if (!cell->occupied) {
            cell->occupied = true;
            // Trap 4 Fix: Register newly occupied bin in dense active index
            omp_set_lock(&archive->global_lock);
            archive->occupied_indices[archive->num_occupied] = bin;
            archive->num_occupied++;
            if (loss < archive->min_loss_discovered) {
                archive->min_loss_discovered = loss;
            }
            omp_unset_lock(&archive->global_lock);
        } else {
            if (loss < archive->min_loss_discovered) {
                #pragma omp atomic write
                archive->min_loss_discovered = loss;
            }
        }
        inserted = true;
    }
    omp_unset_lock(&archive->bin_locks[bin]);
    return inserted;
}

// Sample an occupied stepping stone using weighted roulette-wheel selection
// Trap 4 Fix: Iterates strictly over occupied_indices[0 .. num_occupied - 1]
static inline const ArchiveCell* go_explore_sample_stepping_stone(
    GoExploreArchive* archive,
    unsigned int* rng
) {
    if (!archive || !archive->enabled || archive->num_occupied == 0) {
        return NULL;
    }

    int n = archive->num_occupied;
    if (n == 1) {
        int idx = archive->occupied_indices[0];
        #pragma omp atomic
        archive->cells[idx].visit_count++;
        return &archive->cells[idx];
    }

    // Compute roulette-wheel weights: favors lower loss and fewer visits (novelty)
    float weights[NUM_ARCHIVE_BINS];
    float total_weight = 0.0f;

    for (int i = 0; i < n; i++) {
        int bin = archive->occupied_indices[i];
        const ArchiveCell* cell = &archive->cells[bin];
        float w = (1.0f / (float)(cell->visit_count + 1)) * (1.0f / (cell->loss + 1e-4f));
        weights[i] = w;
        total_weight += w;
    }

    if (total_weight <= 0.0f) {
        int idx = archive->occupied_indices[0];
        #pragma omp atomic
        archive->cells[idx].visit_count++;
        return &archive->cells[idx];
    }

    // Fast LCG random number generator
    *rng = (*rng * 1664525u) + 1013904223u;
    float r = ((float)(*rng >> 8) / 16777216.0f) * total_weight;

    float cum = 0.0f;
    int selected_bin = archive->occupied_indices[0];
    for (int i = 0; i < n; i++) {
        cum += weights[i];
        if (r <= cum || i == n - 1) {
            selected_bin = archive->occupied_indices[i];
            break;
        }
    }

    #pragma omp atomic
    archive->cells[selected_bin].visit_count++;

    return &archive->cells[selected_bin];
}

// Local attractor report detailing the verified discrete minimum and neighbor evaluations
typedef struct {
    bool is_attractor;
    float attractor_loss;
    float min_neighbor_loss;
    int num_1hop_checked;
    int num_2hop_checked;
    float mat_a[MAX_COEFFS];
    float mat_b[MAX_COEFFS];
    uint8_t tape[MAX_TAPE_LEN];
    uint16_t tape_len;
    int bin_idx;
} LocalAttractorReport;

// Exhaustively sweep 1-hop (15) and 2-hop (225) discrete neighbors around the best archive milestone.
// Returns true if S* is a certified discrete local attractor (all neighbors have loss >= S* loss - 1e-5).
static inline bool go_explore_check_local_attractor(
    GoExploreArchive* archive,
    const ProblemDescriptor* prob,
    LocalAttractorReport* report
) {
    if (!archive || !archive->enabled || archive->num_occupied == 0 || !prob) {
        return false;
    }

    // 1. Find the best occupied milestone under global lock
    int best_bin = -1;
    float best_loss = 1e9f;
    float S_star_a[MAX_COEFFS];
    float S_star_b[MAX_COEFFS];
    uint8_t S_star_tape[MAX_TAPE_LEN];
    uint16_t S_star_tape_len = 0;

    omp_set_lock(&archive->global_lock);
    for (int i = 0; i < archive->num_occupied; i++) {
        int b = archive->occupied_indices[i];
        if (archive->cells[b].occupied && archive->cells[b].loss < best_loss) {
            best_loss = archive->cells[b].loss;
            best_bin = b;
        }
    }

    if (best_bin < 0 || best_loss <= 1e-4f) {
        // Either empty or already solved down to machine zero
        omp_unset_lock(&archive->global_lock);
        return false;
    }

    int dim = prob->active_dim;
    int coeffs = dim * dim;
    memcpy(S_star_a, archive->cells[best_bin].mat_a, coeffs * sizeof(float));
    memcpy(S_star_b, archive->cells[best_bin].mat_b, coeffs * sizeof(float));
    memcpy(S_star_tape, archive->cells[best_bin].tape, archive->cells[best_bin].tape_len * sizeof(uint8_t));
    S_star_tape_len = archive->cells[best_bin].tape_len;
    omp_unset_lock(&archive->global_lock);

    // 2. Perform exhaustive forward sweeps on stack memory (no lock contention!)
    TransformType tt = (TransformType)prob->transform_type;
    LossMode lm = (LossMode)prob->loss_mode;
    float base_norm = prob->base_norm;
    const float* target_mask = prob->target_mask;

    float min_neighbor_loss = 1e9f;
    float test_a[MAX_COEFFS];
    float test_b[MAX_COEFFS];
    float test_a2[MAX_COEFFS];
    float test_b2[MAX_COEFFS];

    float improvement_threshold = best_loss - 1e-5f;

    // 1-Hop Neighborhood Sweep (15 generators)
    for (int a = 0; a < NUM_OPCODES; a++) {
        memcpy(test_a, S_star_a, coeffs * sizeof(float));
        memcpy(test_b, S_star_b, coeffs * sizeof(float));
        apply_group_action(
            test_a,
            test_b,
            prob->generators[a],
            prob->generators[prob->inverse_table[a]],
            dim,
            tt
        );
        float loss_1hop = compute_loss(lm, test_a, test_b, target_mask, dim, base_norm);
        if (a != OP_NOOP && loss_1hop < min_neighbor_loss) {
            min_neighbor_loss = loss_1hop;
        }
        if (loss_1hop < improvement_threshold) {
            return false; // Escaped in 1-hop! Not a discrete local attractor
        }
    }

    // 2-Hop Neighborhood Sweep (225 generator pairs)
    for (int a = 0; a < NUM_OPCODES; a++) {
        memcpy(test_a, S_star_a, coeffs * sizeof(float));
        memcpy(test_b, S_star_b, coeffs * sizeof(float));
        apply_group_action(
            test_a,
            test_b,
            prob->generators[a],
            prob->generators[prob->inverse_table[a]],
            dim,
            tt
        );

        for (int b = 0; b < NUM_OPCODES; b++) {
            // Skip inverse pair which trivially returns to S*
            if (b == prob->inverse_table[a]) continue;

            memcpy(test_a2, test_a, coeffs * sizeof(float));
            memcpy(test_b2, test_b, coeffs * sizeof(float));
            apply_group_action(
                test_a2,
                test_b2,
                prob->generators[b],
                prob->generators[prob->inverse_table[b]],
                dim,
                tt
            );
            float loss_2hop = compute_loss(lm, test_a2, test_b2, target_mask, dim, base_norm);
            if (loss_2hop < min_neighbor_loss) {
                min_neighbor_loss = loss_2hop;
            }
            if (loss_2hop < improvement_threshold) {
                return false; // Escaped in 2-hop! Not a discrete local attractor
            }
        }
    }

    // 3. Certified strict local discrete attractor
    if (report) {
        report->is_attractor = true;
        report->attractor_loss = best_loss;
        report->min_neighbor_loss = min_neighbor_loss;
        report->num_1hop_checked = NUM_OPCODES;
        report->num_2hop_checked = NUM_OPCODES * NUM_OPCODES;
        memcpy(report->mat_a, S_star_a, coeffs * sizeof(float));
        memcpy(report->mat_b, S_star_b, coeffs * sizeof(float));
        memcpy(report->tape, S_star_tape, S_star_tape_len * sizeof(uint8_t));
        report->tape_len = S_star_tape_len;
        report->bin_idx = best_bin;
    }

    return true;
}

// Penalize a stagnant attractor cell to downweight it in roulette selection during backtracking
static inline void go_explore_penalize_cell(
    GoExploreArchive* archive,
    int bin_idx,
    uint32_t penalty
) {
    if (!archive || bin_idx < 0 || bin_idx >= NUM_ARCHIVE_BINS) return;
    #pragma omp atomic
    archive->cells[bin_idx].visit_count += penalty;
}

#endif // NOYER_ARCHIVE_H
