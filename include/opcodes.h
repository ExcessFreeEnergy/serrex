#ifndef NOYER_OPCODES_H
#define NOYER_OPCODES_H

#include "noyer_core.h"
#include <math.h>
#include <string.h>

#define TORUS_ALPHA 0.05f

// Opcode index enumeration
enum {
    OP_NOOP = 0,
    OP_GEN_1 = 1,
    OP_GEN_2 = 2,
    OP_GEN_3 = 3,
    OP_GEN_4 = 4,
    OP_GEN_5 = 5,
    OP_GEN_6 = 6,
    OP_GEN_7 = 7,
    OP_GEN_8 = 8,
    OP_GEN_9 = 9,
    OP_GEN_10 = 10,
    OP_GEN_11 = 11,
    OP_GEN_12 = 12,
    OP_GEN_13 = 13,
    OP_GEN_14 = 14,

    // Aliases
    OP_1 = 1, OP_2 = 2, OP_3 = 3, OP_4 = 4, OP_5 = 5,
    OP_6 = 6, OP_7 = 7, OP_8 = 8, OP_9 = 9, OP_10 = 10,
    OP_11 = 11, OP_12 = 12, OP_13 = 13, OP_14 = 14
};

// Static inverse tables for O(1) lookup
static const uint8_t INVERSE_TABLE_SOLVABLE[NUM_OPCODES] = {
    0, 3, 4, 1, 2, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13
};

static const uint8_t INVERSE_TABLE_SYMPLECTIC[NUM_OPCODES] = {
    0, 3, 4, 1, 2, 6, 5, 8, 7, 10, 9, 11, 12, 14, 13
};

// Helper: initialize an n x n matrix to identity
static inline void mat_identity_f(float* m, int dim) {
    memset(m, 0, dim * dim * sizeof(float));
    for (int i = 0; i < dim; i++) {
        m[i * dim + i] = 1.0f;
    }
}

static inline void mat_identity_d(double* m, int dim) {
    memset(m, 0, dim * dim * sizeof(double));
    for (int i = 0; i < dim; i++) {
        m[i * dim + i] = 1.0;
    }
}

// Generate the 15 SL(d) solvable generators in single precision
static inline void generate_solvable_isa(float generators[NUM_OPCODES][MAX_COEFFS], uint8_t inverse_table[NUM_OPCODES], int dim, float alpha) {
    memcpy(inverse_table, INVERSE_TABLE_SOLVABLE, NUM_OPCODES * sizeof(uint8_t));

    for (int op = 0; op < NUM_OPCODES; op++) {
        mat_identity_f(generators[op], dim);
    }

    int half_dim = dim / 2;
    float ea = expf(alpha);
    float e_inv = expf(-alpha);

    // OP_0: Identity / NOOP
    // (Already identity)

    // OP_1: Transv_{01}^+ = I + e_0 * e_1^T
    generators[1][0 * dim + 1] += 1.0f;

    // OP_2: Transv_{10}^+ = I + e_1 * e_0^T
    generators[2][1 * dim + 0] += 1.0f;

    // OP_3: Transv_{01}^- = I - e_0 * e_1^T
    generators[3][0 * dim + 1] -= 1.0f;

    // OP_4: Transv_{10}^- = I - e_1 * e_0^T
    generators[4][1 * dim + 0] -= 1.0f;

    // OP_5: SignedSwap_{01}: (x0, x1) -> (x1, -x0)
    // det = +1
    generators[5][0 * dim + 0] = 0.0f;
    generators[5][1 * dim + 1] = 0.0f;
    generators[5][0 * dim + 1] = 1.0f;
    generators[5][1 * dim + 0] = -1.0f;

    // OP_6: SignedSwap_{01}^{-1}: (x0, x1) -> (-x1, x0)
    // det = +1
    generators[6][0 * dim + 0] = 0.0f;
    generators[6][1 * dim + 1] = 0.0f;
    generators[6][0 * dim + 1] = -1.0f;
    generators[6][1 * dim + 0] = 1.0f;

    // OP_7: SignedSwap_{0, d/2}: (x0, x_half) -> (x_half, -x0)
    generators[7][0 * dim + 0] = 0.0f;
    generators[7][half_dim * dim + half_dim] = 0.0f;
    generators[7][0 * dim + half_dim] = 1.0f;
    generators[7][half_dim * dim + 0] = -1.0f;

    // OP_8: SignedSwap_{0, d/2}^{-1}: (x0, x_half) -> (-x_half, x0)
    generators[8][0 * dim + 0] = 0.0f;
    generators[8][half_dim * dim + half_dim] = 0.0f;
    generators[8][0 * dim + half_dim] = -1.0f;
    generators[8][half_dim * dim + 0] = 1.0f;

    // OP_9: SignedBraid^+: e_k -> e_{k+1} (k < d - 1), e_{d-1} -> -e_0
    // For even d, det = +1
    memset(generators[9], 0, dim * dim * sizeof(float));
    for (int k = 0; k < dim - 1; k++) {
        generators[9][(k + 1) * dim + k] = 1.0f;
    }
    generators[9][0 * dim + (dim - 1)] = -1.0f;

    // OP_10: SignedBraid^-: transpose of OP_9
    memset(generators[10], 0, dim * dim * sizeof(float));
    for (int k = 0; k < dim - 1; k++) {
        generators[10][k * dim + (k + 1)] = 1.0f;
    }
    generators[10][(dim - 1) * dim + 0] = -1.0f;

    // OP_11: Transv_{12}^+ = I + e_1 * e_2^T
    generators[11][1 * dim + 2] += 1.0f;

    // OP_12: Transv_{12}^- = I - e_1 * e_2^T
    generators[12][1 * dim + 2] -= 1.0f;

    // OP_13: Cartan^+ = diag(e^a, e^-a, 1, ...)
    generators[13][0 * dim + 0] = ea;
    generators[13][1 * dim + 1] = e_inv;

    // OP_14: Cartan^- = diag(e^-a, e^a, 1, ...)
    generators[14][0 * dim + 0] = e_inv;
    generators[14][1 * dim + 1] = ea;
}

// Generate the 15 Sp(2n, R) symplectic generators in single precision
static inline void generate_symplectic_isa(float generators[NUM_OPCODES][MAX_COEFFS], uint8_t inverse_table[NUM_OPCODES], int dim, float alpha) {
    memcpy(inverse_table, INVERSE_TABLE_SYMPLECTIC, NUM_OPCODES * sizeof(uint8_t));

    for (int op = 0; op < NUM_OPCODES; op++) {
        mat_identity_f(generators[op], dim);
    }

    int n = dim / 2; // n modes: q in [0, n-1], p in [n, 2n-1]
    int half_n = n / 2;
    float ea = expf(alpha);
    float e_inv = expf(-alpha);

    // OP_0: Identity / NOOP

    // OP_1: SympCoord_{01}^+ = I + (e_0 * e_1^T - e_{n+1} * e_n^T)
    generators[1][0 * dim + 1] += 1.0f;
    generators[1][(n + 1) * dim + n] -= 1.0f;

    // OP_2: SympCoord_{10}^+ = I + (e_1 * e_0^T - e_n * e_{n+1}^T)
    generators[2][1 * dim + 0] += 1.0f;
    generators[2][n * dim + (n + 1)] -= 1.0f;

    // OP_3: SympCoord_{01}^- = I - (e_0 * e_1^T - e_{n+1} * e_n^T)
    generators[3][0 * dim + 1] -= 1.0f;
    generators[3][(n + 1) * dim + n] += 1.0f;

    // OP_4: SympCoord_{10}^- = I - (e_1 * e_0^T - e_n * e_{n+1}^T)
    generators[4][1 * dim + 0] -= 1.0f;
    generators[4][n * dim + (n + 1)] += 1.0f;

    // OP_5: SympMom_0^+ = I + e_n * e_0^T (momentum shear: p0 -> p0 + q0)
    generators[5][n * dim + 0] += 1.0f;

    // OP_6: SympMom_0^- = I - e_n * e_0^T
    generators[6][n * dim + 0] -= 1.0f;

    // OP_7: SympPos_0^+ = I + e_0 * e_n^T (position shear: q0 -> q0 + p0)
    generators[7][0 * dim + n] += 1.0f;

    // OP_8: SympPos_0^- = I - e_0 * e_n^T
    generators[8][0 * dim + n] -= 1.0f;

    // OP_9: SympRot_0^+: (q0, p0) -> (p0, -q0)
    generators[9][0 * dim + 0] = 0.0f;
    generators[9][n * dim + n] = 0.0f;
    generators[9][n * dim + 0] = 1.0f;
    generators[9][0 * dim + n] = -1.0f;

    // OP_10: SympRot_0^-: (q0, p0) -> (-p0, q0)
    generators[10][0 * dim + 0] = 0.0f;
    generators[10][n * dim + n] = 0.0f;
    generators[10][n * dim + 0] = -1.0f;
    generators[10][0 * dim + n] = 1.0f;

    // OP_11: SympPairSwap_{01}: (q0, p0) <-> (q1, p1) (Self-inverse)
    generators[11][0 * dim + 0] = 0.0f;
    generators[11][1 * dim + 1] = 0.0f;
    generators[11][0 * dim + 1] = 1.0f;
    generators[11][1 * dim + 0] = 1.0f;

    generators[11][n * dim + n] = 0.0f;
    generators[11][(n + 1) * dim + (n + 1)] = 0.0f;
    generators[11][n * dim + (n + 1)] = 1.0f;
    generators[11][(n + 1) * dim + n] = 1.0f;

    // OP_12: SympPairSwap_{0, n/2}: (q0, p0) <-> (q_{half_n}, p_{half_n}) (Self-inverse)
    generators[12][0 * dim + 0] = 0.0f;
    generators[12][half_n * dim + half_n] = 0.0f;
    generators[12][0 * dim + half_n] = 1.0f;
    generators[12][half_n * dim + 0] = 1.0f;

    generators[12][n * dim + n] = 0.0f;
    generators[12][(n + half_n) * dim + (n + half_n)] = 0.0f;
    generators[12][n * dim + (n + half_n)] = 1.0f;
    generators[12][(n + half_n) * dim + n] = 1.0f;

    // OP_13: SympTorus^+: q0 -> e^a q0, p0 -> e^-a p0
    generators[13][0 * dim + 0] = ea;
    generators[13][n * dim + n] = e_inv;

    // OP_14: SympTorus^-: q0 -> e^-a q0, p0 -> e^a p0
    generators[14][0 * dim + 0] = e_inv;
    generators[14][n * dim + n] = ea;
}

// Double-precision variants for reset scrambling accumulation
static inline void generate_solvable_isa_double(double generators[NUM_OPCODES][MAX_COEFFS], int dim, double alpha) {
    for (int op = 0; op < NUM_OPCODES; op++) {
        mat_identity_d(generators[op], dim);
    }
    int half_dim = dim / 2;
    double ea = exp(alpha);
    double e_inv = exp(-alpha);

    generators[1][0 * dim + 1] += 1.0;
    generators[2][1 * dim + 0] += 1.0;
    generators[3][0 * dim + 1] -= 1.0;
    generators[4][1 * dim + 0] -= 1.0;

    generators[5][0 * dim + 0] = 0.0;
    generators[5][1 * dim + 1] = 0.0;
    generators[5][0 * dim + 1] = 1.0;
    generators[5][1 * dim + 0] = -1.0;

    generators[6][0 * dim + 0] = 0.0;
    generators[6][1 * dim + 1] = 0.0;
    generators[6][0 * dim + 1] = -1.0;
    generators[6][1 * dim + 0] = 1.0;

    generators[7][0 * dim + 0] = 0.0;
    generators[7][half_dim * dim + half_dim] = 0.0;
    generators[7][0 * dim + half_dim] = 1.0;
    generators[7][half_dim * dim + 0] = -1.0;

    generators[8][0 * dim + 0] = 0.0;
    generators[8][half_dim * dim + half_dim] = 0.0;
    generators[8][0 * dim + half_dim] = -1.0;
    generators[8][half_dim * dim + 0] = 1.0;

    memset(generators[9], 0, dim * dim * sizeof(double));
    for (int k = 0; k < dim - 1; k++) {
        generators[9][(k + 1) * dim + k] = 1.0;
    }
    generators[9][0 * dim + (dim - 1)] = -1.0;

    memset(generators[10], 0, dim * dim * sizeof(double));
    for (int k = 0; k < dim - 1; k++) {
        generators[10][k * dim + (k + 1)] = 1.0;
    }
    generators[10][(dim - 1) * dim + 0] = -1.0;

    generators[11][1 * dim + 2] += 1.0;
    generators[12][1 * dim + 2] -= 1.0;

    generators[13][0 * dim + 0] = ea;
    generators[13][1 * dim + 1] = e_inv;

    generators[14][0 * dim + 0] = e_inv;
    generators[14][1 * dim + 1] = ea;
}

static inline void generate_symplectic_isa_double(double generators[NUM_OPCODES][MAX_COEFFS], int dim, double alpha) {
    for (int op = 0; op < NUM_OPCODES; op++) {
        mat_identity_d(generators[op], dim);
    }
    int n = dim / 2;
    int half_n = n / 2;
    double ea = exp(alpha);
    double e_inv = exp(-alpha);

    generators[1][0 * dim + 1] += 1.0;
    generators[1][(n + 1) * dim + n] -= 1.0;

    generators[2][1 * dim + 0] += 1.0;
    generators[2][n * dim + (n + 1)] -= 1.0;

    generators[3][0 * dim + 1] -= 1.0;
    generators[3][(n + 1) * dim + n] += 1.0;

    generators[4][1 * dim + 0] -= 1.0;
    generators[4][n * dim + (n + 1)] += 1.0;

    generators[5][n * dim + 0] += 1.0;
    generators[6][n * dim + 0] -= 1.0;

    generators[7][0 * dim + n] += 1.0;
    generators[8][0 * dim + n] -= 1.0;

    generators[9][0 * dim + 0] = 0.0;
    generators[9][n * dim + n] = 0.0;
    generators[9][n * dim + 0] = 1.0;
    generators[9][0 * dim + n] = -1.0;

    generators[10][0 * dim + 0] = 0.0;
    generators[10][n * dim + n] = 0.0;
    generators[10][n * dim + 0] = -1.0;
    generators[10][0 * dim + n] = 1.0;

    generators[11][0 * dim + 0] = 0.0;
    generators[11][1 * dim + 1] = 0.0;
    generators[11][0 * dim + 1] = 1.0;
    generators[11][1 * dim + 0] = 1.0;

    generators[11][n * dim + n] = 0.0;
    generators[11][(n + 1) * dim + (n + 1)] = 0.0;
    generators[11][n * dim + (n + 1)] = 1.0;
    generators[11][(n + 1) * dim + n] = 1.0;

    generators[12][0 * dim + 0] = 0.0;
    generators[12][half_n * dim + half_n] = 0.0;
    generators[12][0 * dim + half_n] = 1.0;
    generators[12][half_n * dim + 0] = 1.0;

    generators[12][n * dim + n] = 0.0;
    generators[12][(n + half_n) * dim + (n + half_n)] = 0.0;
    generators[12][n * dim + (n + half_n)] = 1.0;
    generators[12][(n + half_n) * dim + n] = 1.0;

    generators[13][0 * dim + 0] = ea;
    generators[13][n * dim + n] = e_inv;

    generators[14][0 * dim + 0] = e_inv;
    generators[14][n * dim + n] = ea;
}

#endif // NOYER_OPCODES_H
