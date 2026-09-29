#ifndef NOYER_HOMOTOPY_H
#define NOYER_HOMOTOPY_H

#include "noyer_core.h"
#include "opcodes.h"
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <math.h>

#define MAX_SCRAMBLE_STEPS 16

// Double-precision matrix multiplication: out = a * b
static inline void matmul_d(double* out, const double* a, const double* b, int dim) {
    double temp[MAX_COEFFS];
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            double sum = 0.0;
            for (int k = 0; k < dim; k++) {
                sum += a[i * dim + k] * b[k * dim + j];
            }
            temp[i * dim + j] = sum;
        }
    }
    memcpy(out, temp, dim * dim * sizeof(double));
}

// Generate random scramble sequence with non-backtracking walks
// k = floor(lambda * max_k)
static inline int generate_scramble_tape(
    uint8_t* tape,
    float lambda,
    int max_k,
    const uint8_t* inv_table,
    int num_opcodes,
    unsigned int* rng
) {
    if (max_k <= 0) return 0;
    if (lambda < 0.0f) lambda = 0.0f;
    if (lambda > 1.0f) lambda = 1.0f;

    // k(lambda) = 1 + floor(lambda * (max_k - 1)), guaranteeing k >= 1 for all lambda in [0, 1]
    int k = 1 + (int)floorf(lambda * (float)(max_k - 1));
    if (k > max_k) k = max_k;
    if (k < 1) k = 1;

    uint8_t prev_op = OP_NOOP;
    for (int i = 0; i < k; i++) {
        uint8_t op;
        int attempts = 0;
        do {
            // Pick from [1, num_opcodes - 1] (avoiding OP_NOOP)
            // LCG pseudo-random step
            *rng = (*rng * 1664525u) + 1013904223u;
            op = 1 + ((*rng >> 16) % (num_opcodes - 1));
            attempts++;
        } while (attempts < 10 && prev_op != OP_NOOP && op == inv_table[prev_op]);

        tape[i] = op;
        prev_op = op;
    }
    return k;
}

// Produce the ground-truth optimal un-scrambling sequence:
// Reverse traversal with algebraic inverses
static inline int generate_optimal_solution(
    const uint8_t* scramble_tape,
    int k,
    const uint8_t* inv_table,
    uint8_t* solution_tape
) {
    for (int i = 0; i < k; i++) {
        uint8_t orig_op = scramble_tape[k - 1 - i];
        solution_tape[i] = inv_table[orig_op];
    }
    return k;
}

// Apply scramble transformation using double-precision accumulation
static inline void apply_homotopy_scramble(
    float* mat_a_out,
    float* mat_b_out,
    const float* canonical_a,
    const float* canonical_b,
    const uint8_t* tape,
    int k,
    int benchmark_id,
    int dim,
    float alpha,
    int transform_type
) {
    if (k == 0) {
        if (canonical_a && mat_a_out) memcpy(mat_a_out, canonical_a, dim * dim * sizeof(float));
        if (canonical_b && mat_b_out) memcpy(mat_b_out, canonical_b, dim * dim * sizeof(float));
        return;
    }

    // Generate double precision generator matrices
    double gen_d[NUM_OPCODES][MAX_COEFFS];
    if (benchmark_id == 0) {
        generate_solvable_isa_double(gen_d, dim, (double)alpha);
    } else {
        generate_symplectic_isa_double(gen_d, dim, (double)alpha);
    }

    // Accumulate M = G_{tape[k-1]} * ... * G_{tape[0]}
    double m_cum[MAX_COEFFS];
    mat_identity_d(m_cum, dim);

    for (int i = 0; i < k; i++) {
        uint8_t op = tape[i];
        matmul_d(m_cum, gen_d[op], m_cum, dim);
    }

    if (transform_type == TRANSFORM_LEFT_MULT) {
        // mat_a_out = M * canonical_a
        double c_a[MAX_COEFFS];
        for (int i = 0; i < dim * dim; i++) c_a[i] = (double)canonical_a[i];
        double res[MAX_COEFFS];
        matmul_d(res, m_cum, c_a, dim);
        for (int i = 0; i < dim * dim; i++) mat_a_out[i] = (float)res[i];
    } else {
        // TRANSFORM_CONJUGACY_PAIR:
        // Compute M_inv = G_{tape[0]}^-1 * ... * G_{tape[k-1]}^-1
        // which is equivalent to inverting the sequence in reverse
        const uint8_t* inv_table = (benchmark_id == 0) ? INVERSE_TABLE_SOLVABLE : INVERSE_TABLE_SYMPLECTIC;
        double m_inv[MAX_COEFFS];
        mat_identity_d(m_inv, dim);

        for (int i = 0; i < k; i++) {
            uint8_t inv_op = inv_table[tape[i]];
            matmul_d(m_inv, m_inv, gen_d[inv_op], dim);
        }

        // A = M * A0 * M_inv
        double a0_d[MAX_COEFFS], b0_d[MAX_COEFFS];
        for (int i = 0; i < dim * dim; i++) {
            a0_d[i] = (double)canonical_a[i];
            b0_d[i] = (double)canonical_b[i];
        }

        double tmp[MAX_COEFFS], final_a[MAX_COEFFS], final_b[MAX_COEFFS];
        matmul_d(tmp, m_cum, a0_d, dim);
        matmul_d(final_a, tmp, m_inv, dim);

        matmul_d(tmp, m_cum, b0_d, dim);
        matmul_d(final_b, tmp, m_inv, dim);

        for (int i = 0; i < dim * dim; i++) {
            mat_a_out[i] = (float)final_a[i];
            mat_b_out[i] = (float)final_b[i];
        }
    }
}

// Update per-environment self-paced ADR curriculum
static inline void update_adr_curriculum(
    float* lambda,
    int* count,
    int* successes,
    bool episode_success,
    int window,
    float thresh_pass,
    float thresh_fail,
    float step
) {
    (*count)++;
    if (episode_success) {
        (*successes)++;
    }

    if (*count >= window) {
        float pass_rate = (float)(*successes) / (float)(*count);
        if (pass_rate >= thresh_pass) {
            *lambda = fminf(1.0f, *lambda + step);
        } else if (pass_rate < thresh_fail) {
            *lambda = fmaxf(0.0f, *lambda - step);
        }
        *count = 0;
        *successes = 0;
    }
}

#endif // NOYER_HOMOTOPY_H
