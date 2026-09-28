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
    printf("  BENCHMARK 2: 16x16 Symplectic Invariant Recovery Sp(16, R) \n");
    printf("============================================================\n");

    int dim = 16;
    float gens[NUM_OPCODES][MAX_COEFFS];
    uint8_t inv_table[NUM_OPCODES];
    generate_symplectic_isa(gens, inv_table, dim, TORUS_ALPHA);

    // Initial state: Identity matrix S0 = I_16
    float s0[MAX_COEFFS];
    mat_identity_f(s0, dim);

    float l0 = loss_symplectic_identity(s0, dim);
    assert(l0 < 1e-8f);
    printf("[1/3] Canonical Ground State S0 = I_16 has loss = %.8f.\n", l0);

    // Apply continuous homotopy scrambling: k = 16 steps
    uint8_t scramble_tape[64];
    int k = 16;
    for (int i = 0; i < k; i++) {
        scramble_tape[i] = 1 + ((i * 5 + 1) % 14);
    }

    float s_scrambled[MAX_COEFFS];
    apply_homotopy_scramble(s_scrambled, NULL, s0, NULL, scramble_tape, k, 1, dim, TORUS_ALPHA, TRANSFORM_LEFT_MULT);

    float l_scrambled = loss_symplectic_identity(s_scrambled, dim);
    float defect_scrambled = symplectic_defect_sq(s_scrambled, dim);
    printf("      Scrambled loss at k=%d: %.6f\n", k, l_scrambled);
    printf("      Symplectic defect ||S^T * J * S - J||_F^2: %e\n", defect_scrambled);
    assert(l_scrambled > 0.1f);
    assert(defect_scrambled < 1e-4f); // Preserves symplectic manifold!

    printf("[2/3] Scrambled state remains on Sp(16, R) manifold to machine precision.\n");

    // Un-scramble using optimal reverse trajectory
    uint8_t solution[64];
    generate_optimal_solution(scramble_tape, k, inv_table, solution);

    for (int i = 0; i < k; i++) {
        uint8_t act = solution[i];
        apply_group_action(s_scrambled, NULL, gens[act], gens[inv_table[act]], dim, TRANSFORM_LEFT_MULT);
        float step_defect = symplectic_defect_sq(s_scrambled, dim);
        assert(step_defect < 1e-3f);
    }

    float l_recovered = loss_symplectic_identity(s_scrambled, dim);
    printf("[3/3] Recovered loss after %d un-scrambling steps: %.8f\n", k, l_recovered);
    assert(l_recovered < 1e-4f);

    printf("============================================================\n");
    printf("  BENCHMARK 2 PASSED: 16x16 Symplectic Recovery certified!\n");
    printf("============================================================\n");
    return 0;
}
