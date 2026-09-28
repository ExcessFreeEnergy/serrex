#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <assert.h>
#include <math.h>

#include "noyer.h"
#include "opcodes.h"
#include "invariants.h"
#include "homotopy.h"
#include "engine.h"
#include "rewriter.h"

int main(void) {
    printf("============================================================\n");
    printf("  BENCHMARK 1: Lie's Theorem Solvability Verification (d = 8) \n");
    printf("============================================================\n");

    int dim = 8;
    float gens[NUM_OPCODES][MAX_COEFFS];
    uint8_t inv_table[NUM_OPCODES];
    generate_solvable_isa(gens, inv_table, dim, TORUS_ALPHA);

    // Initial solvable pair (A0, B0) satisfying [B0, A0] = A0 in upper-triangular Borel form
    float a0[MAX_COEFFS], b0[MAX_COEFFS];
    memset(a0, 0, dim * dim * sizeof(float));
    memset(b0, 0, dim * dim * sizeof(float));

    for (int i = 0; i < dim - 1; i++) {
        a0[i * dim + (i + 1)] = 1.0f;
    }
    for (int i = 0; i < dim; i++) {
        b0[i * dim + i] = (float)(dim - 1 - i);
    }

    // Verify Lie bracket [B0, A0] = B0 * A0 - A0 * B0 == A0
    float ba[MAX_COEFFS], ab[MAX_COEFFS];
    matmul_fast(ba, b0, a0, dim);
    matmul_fast(ab, a0, b0, dim);

    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            float comm = ba[i * dim + j] - ab[i * dim + j];
            float expected = a0[i * dim + j];
            assert(fabsf(comm - expected) < 1e-5f);
        }
    }
    printf("[1/3] Lie bracket [B0, A0] = A0 verified to machine precision.\n");

    // Initial loss should be zero (both are upper triangular)
    float base_norm = frobenius_norm_sq(a0, dim) + frobenius_norm_sq(b0, dim);
    float l0 = loss_lie_solvability(a0, b0, dim, base_norm);
    assert(l0 < 1e-6f);
    printf("[2/3] Canonical Borel ground state loss = %.8f (target achieved).\n", l0);

    // Apply continuous homotopy scrambling: k = 14 steps
    uint8_t scramble_tape[64];
    int k = 14;
    for (int i = 0; i < k; i++) {
        scramble_tape[i] = 1 + (i * 3 % 14);
    }

    float a_scrambled[MAX_COEFFS], b_scrambled[MAX_COEFFS];
    apply_homotopy_scramble(a_scrambled, b_scrambled, a0, b0, scramble_tape, k, 0, dim, TORUS_ALPHA, TRANSFORM_CONJUGACY_PAIR);

    float l_scrambled = loss_lie_solvability(a_scrambled, b_scrambled, dim, base_norm);
    printf("      Scrambled loss at k=%d: %.6f\n", k, l_scrambled);
    assert(l_scrambled > 0.1f);

    // Un-scramble using optimal reverse trajectory
    uint8_t solution[64];
    generate_optimal_solution(scramble_tape, k, inv_table, solution);

    for (int i = 0; i < k; i++) {
        uint8_t act = solution[i];
        apply_group_action(a_scrambled, b_scrambled, gens[act], gens[inv_table[act]], dim, TRANSFORM_CONJUGACY_PAIR);
    }

    float l_recovered = loss_lie_solvability(a_scrambled, b_scrambled, dim, base_norm);
    printf("[3/3] Recovered loss after %d un-scrambling steps: %.8f\n", k, l_recovered);
    assert(l_recovered < 1e-4f);

    printf("============================================================\n");
    printf("  BENCHMARK 1 PASSED: Lie Solvability un-scrambling certified!\n");
    printf("============================================================\n");
    return 0;
}
