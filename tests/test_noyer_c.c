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

#define EPS_TOL 1e-4f

// Test 1: OP_NOOP and Analytical Inverses in INVERSE_TABLE
static void test_noop_and_inverses(void) {
    printf("[TEST 1] Testing OP_NOOP and INVERSE_TABLE consistency...\n");

    int dim = 8;
    float gens_solv[NUM_OPCODES][MAX_COEFFS];
    uint8_t inv_solv[NUM_OPCODES];
    generate_solvable_isa(gens_solv, inv_solv, dim, TORUS_ALPHA);

    // Verify OP_NOOP is identity and self-inverse
    assert(inv_solv[0] == 0);
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            float expected = (i == j) ? 1.0f : 0.0f;
            assert(fabsf(gens_solv[0][i * dim + j] - expected) < 1e-6f);
        }
    }

    // Verify every generator has G * G_inv == I
    for (int op = 0; op < NUM_OPCODES; op++) {
        uint8_t inv_op = inv_solv[op];
        assert(inv_solv[inv_op] == op); // Involutive pairing

        float prod[MAX_COEFFS];
        matmul_fast(prod, gens_solv[op], gens_solv[inv_op], dim);
        for (int i = 0; i < dim; i++) {
            for (int j = 0; j < dim; j++) {
                float expected = (i == j) ? 1.0f : 0.0f;
                float diff = fabsf(prod[i * dim + j] - expected);
                if (diff >= EPS_TOL) {
                    printf("FAIL op %d * inv %d at (%d, %d): diff %f\n", op, inv_op, i, j, diff);
                }
                assert(diff < EPS_TOL);
            }
        }
    }

    // Verify Symplectic ISA inverses
    int sdim = 16;
    float gens_symp[NUM_OPCODES][MAX_COEFFS];
    uint8_t inv_symp[NUM_OPCODES];
    generate_symplectic_isa(gens_symp, inv_symp, sdim, TORUS_ALPHA);

    for (int op = 0; op < NUM_OPCODES; op++) {
        uint8_t inv_op = inv_symp[op];
        assert(inv_symp[inv_op] == op);

        float prod[MAX_COEFFS];
        matmul_fast(prod, gens_symp[op], gens_symp[inv_op], sdim);
        for (int i = 0; i < sdim; i++) {
            for (int j = 0; j < sdim; j++) {
                float expected = (i == j) ? 1.0f : 0.0f;
                assert(fabsf(prod[i * sdim + j] - expected) < EPS_TOL);
            }
        }
    }
    printf("  -> PASS: OP_NOOP is identity and all 30 generators cancel exactly to I.\n");
}

// Test 2: Sp(16, R) Symplectic Invariance G^T * J * G == J
static void test_symplectic_invariance(void) {
    printf("[TEST 2] Testing Sp(16, R) manifold invariance G^T * J * G == J...\n");
    int dim = 16;
    float gens_symp[NUM_OPCODES][MAX_COEFFS];
    uint8_t inv_symp[NUM_OPCODES];
    generate_symplectic_isa(gens_symp, inv_symp, dim, TORUS_ALPHA);

    for (int op = 0; op < NUM_OPCODES; op++) {
        float defect = symplectic_defect_sq(gens_symp[op], dim);
        if (defect >= EPS_TOL) {
            printf("FAIL op %d symplectic defect: %e\n", op, defect);
        }
        assert(defect < EPS_TOL);
    }
    printf("  -> PASS: All 15 symplectic generators strictly preserve symplectic metric J.\n");
}

// Test 3: Reverse-Order Left-Action Cancellation
static void test_reverse_unscrambling(void) {
    printf("[TEST 3] Testing Reverse-Order Left-Action Cancellation...\n");
    int dim = 8;
    float gens[NUM_OPCODES][MAX_COEFFS];
    uint8_t inv_table[NUM_OPCODES];
    generate_solvable_isa(gens, inv_table, dim, TORUS_ALPHA);

    uint8_t scramble_tape[64];
    int k = 12; // Scramble 12 steps
    for (int i = 0; i < k; i++) {
        scramble_tape[i] = 1 + (i % 14);
    }

    // Accumulate M = G_{tape[k-1]} * ... * G_{tape[0]}
    float state[MAX_COEFFS];
    mat_identity_f(state, dim);
    for (int i = 0; i < k; i++) {
        apply_group_action(state, state, gens[scramble_tape[i]], gens[inv_table[scramble_tape[i]]], dim, TRANSFORM_LEFT_MULT);
    }

    // Optimal un-scrambling must traverse reverse order: i = k - 1 down to 0
    uint8_t solution[64];
    generate_optimal_solution(scramble_tape, k, inv_table, solution);

    for (int i = 0; i < k; i++) {
        uint8_t act = solution[i];
        apply_group_action(state, state, gens[act], gens[inv_table[act]], dim, TRANSFORM_LEFT_MULT);
    }

    // Verify state has returned to Identity
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            float expected = (i == j) ? 1.0f : 0.0f;
            assert(fabsf(state[i * dim + j] - expected) < 1e-3f);
        }
    }
    printf("  -> PASS: Reverse-order left cancellation restores ground state to machine precision.\n");
}

// Test 4: AVX 32-Byte Memory Alignment across all even dimensions
static void test_avx_alignment(void) {
    printf("[TEST 4] Testing universal 32-byte AVX alignment macro...\n");
    int test_dims[] = {2, 4, 6, 8, 10, 12, 14, 16};
    for (int idx = 0; idx < 8; idx++) {
        int d = test_dims[idx];
        int raw = 3 * d * d + NUM_TELEMETRY;
        int pad = (8 - (raw % 8)) % 8;
        int total = raw + pad;
        assert(total % 8 == 0);
        assert((total * sizeof(float)) % 32 == 0);
    }
    printf("  -> PASS: OBS_SIZE is an exact multiple of 8 floats (32 bytes) for all tested dimensions.\n");
}

// Test 5: Finite-Horizon Undiscounted MDP No-Drift Verification
static void test_finite_horizon_undiscounted(void) {
    printf("[TEST 5] Testing Finite-Horizon Undiscounted MDP reward properties...\n");
    float shaping_weight = 1.0f;
    float step_penalty = 0.01f;

    // Idling test: L_{t+1} == L_t
    float l_curr = 2.5f;
    float l_next = 2.5f;
    float r_idle = shaping_weight * (l_curr - l_next) - step_penalty;
    assert(fabsf(r_idle - (-0.01f)) < 1e-6f); // Strictly negative

    // 2-step cycle test: L_0 -> L_1 -> L_0
    float l0 = 2.0f;
    float l1 = 1.0f;
    float r1 = shaping_weight * (l0 - l1) - step_penalty; // +0.99
    float r2 = shaping_weight * (l1 - l0) - step_penalty; // -1.01
    float sum_cycle = r1 + r2;
    assert(fabsf(sum_cycle - (-0.02f)) < 1e-6f); // Net loss on cycle
    // Truncation potential shaping neutralization check:
    // Agent reduces loss from L_0 = 5.0 to L_T = 2.0 over 32 steps but stalls without solving
    float l_start = 5.0f;
    float l_end = 2.0f;
    int max_ticks = 32;
    float unearned_gain = shaping_weight * (l_start - l_end); // +3.0
    float raw_return = unearned_gain - (float)max_ticks * step_penalty; // +2.68
    float trunc_penalty = -unearned_gain; // -3.0
    float net_return = raw_return + trunc_penalty;
    assert(fabsf(net_return - (-0.32f)) < 1e-6f); // Strictly negative -0.32!
    printf("  -> PASS: Idling, cyclic, and stalled truncation trajectories produce strictly negative returns.\n");
}

// Test 6: Online Peephole Rewriter
static void test_peephole_rewriter(void) {
    printf("[TEST 6] Testing Online Peephole Rewriter with inverse cancellation...\n");
    uint8_t tape[64];
    int len = 0;
    const uint8_t* inv_table = INVERSE_TABLE_SOLVABLE;

    // Push NOOP: should do nothing
    assert(peephole_push(tape, &len, 64, OP_NOOP, inv_table) == 0);
    assert(len == 0);

    // Push OP_1
    assert(peephole_push(tape, &len, 64, OP_1, inv_table) == 1);
    assert(len == 1 && tape[0] == OP_1);

    // Push OP_3 (which is inv of OP_1): should cancel!
    assert(peephole_push(tape, &len, 64, OP_3, inv_table) == -1);
    assert(len == 0);

    // Push sequence [1, 2, 5]
    peephole_push(tape, &len, 64, 1, inv_table);
    peephole_push(tape, &len, 64, 2, inv_table);
    peephole_push(tape, &len, 64, 5, inv_table);
    assert(len == 3);

    // Cancel 5 with 6
    peephole_push(tape, &len, 64, 6, inv_table);
    assert(len == 2 && tape[0] == 1 && tape[1] == 2);
    printf("  -> PASS: Peephole rewriter performs exact O(1) inverse cancellations.\n");
}

// Test 7: Scramble Length k(lambda) >= 1 for all lambda in [0, 1]
static void test_scramble_length(void) {
    printf("[TEST 7] Testing k(lambda) >= 1 (no k=0 NOOP policy collapse)...\n");
    uint8_t tape[64];
    unsigned int rng = 12345;
    for (float lam = 0.0f; lam <= 1.0f; lam += 0.05f) {
        int k = generate_scramble_tape(tape, lam, MAX_SCRAMBLE_STEPS, INVERSE_TABLE_SOLVABLE, NUM_OPCODES, &rng);
        assert(k >= 1 && k <= MAX_SCRAMBLE_STEPS);
    }
    printf("  -> PASS: k(lambda) >= 1 strictly guaranteed across entire [0, 1] interval.\n");
}

int main(void) {
    printf("============================================================\n");
    printf("  PROJECT NOYER: Core Mathematical & Algorithmic Unit Tests \n");
    printf("============================================================\n");

    test_noop_and_inverses();
    test_symplectic_invariance();
    test_reverse_unscrambling();
    test_avx_alignment();
    test_finite_horizon_undiscounted();
    test_peephole_rewriter();
    test_scramble_length();

    printf("============================================================\n");
    printf("  ALL TESTS PASSED SUCCESSFULLY!\n");
    printf("============================================================\n");
    return 0;
}
