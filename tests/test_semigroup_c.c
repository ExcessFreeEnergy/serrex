#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <assert.h>
#include <math.h>
#include <string.h>

#include "noyer.h"

#define EPS_TOL 1e-4f

// Test 1: Gaussian Elimination Matrix Rank Approximation
static void test_matrix_rank_approx(void) {
    printf("[TEST 1] Testing matrix_rank_approx (Gaussian elimination)...\n");

    int dim = 8;
    float mat[MAX_COEFFS];
    memset(mat, 0, sizeof(mat));

    // Full rank identity
    for (int i = 0; i < dim; i++) mat[i * dim + i] = 1.0f;
    int r_id = matrix_rank_approx(mat, dim, 1e-4f);
    assert(r_id == 8);

    // Rank-4 projector
    memset(mat, 0, sizeof(mat));
    for (int i = 0; i < 4; i++) mat[i * dim + i] = 1.0f;
    int r_proj = matrix_rank_approx(mat, dim, 1e-4f);
    assert(r_proj == 4);

    // Rank-2 matrix
    memset(mat, 0, sizeof(mat));
    mat[0 * dim + 0] = 2.0f; mat[0 * dim + 1] = 4.0f;
    mat[1 * dim + 0] = 1.0f; mat[1 * dim + 1] = 2.0f; // Linearly dependent on row 0
    mat[2 * dim + 2] = 5.0f;
    int r_two = matrix_rank_approx(mat, dim, 1e-4f);
    assert(r_two == 2);

    // Zero matrix
    memset(mat, 0, sizeof(mat));
    int r_zero = matrix_rank_approx(mat, dim, 1e-4f);
    assert(r_zero == 0);

    printf("  -> PASS: matrix_rank_approx accurately computes rank across all test matrices.\n");
}

// Test 2: Peephole Rewriter Idempotent Collapse & NO_INVERSE Guard
static void test_peephole_idempotent_and_no_inverse(void) {
    printf("[TEST 2] Testing peephole_push_ex idempotent collapse and NO_INVERSE guard...\n");

    uint8_t tape[MAX_TAPE_LEN];
    int tape_len = 0;
    uint8_t inv_table[NUM_OPCODES];
    memset(inv_table, NO_INVERSE, sizeof(inv_table));

    // Define OP_1 as idempotent projector (bit 1 set in mask)
    // Define OP_2 as invertible with inverse OP_3 (inv_table[2] = 3, inv_table[3] = 2)
    // OP_1 has NO_INVERSE (255)
    uint16_t idemp_mask = (1 << 1);
    inv_table[2] = 3;
    inv_table[3] = 2;

    // Push idempotent OP_1
    int res1 = peephole_push_ex(tape, &tape_len, MAX_TAPE_LEN, 1, inv_table, idemp_mask);
    assert(res1 == 1);
    assert(tape_len == 1);
    assert(tape[0] == 1);

    // Push idempotent OP_1 again: should collapse (P^2 = P)
    int res2 = peephole_push_ex(tape, &tape_len, MAX_TAPE_LEN, 1, inv_table, idemp_mask);
    assert(res2 == 0);
    assert(tape_len == 1);
    assert(tape[0] == 1);

    // Push non-idempotent invertible OP_2
    int res3 = peephole_push_ex(tape, &tape_len, MAX_TAPE_LEN, 2, inv_table, idemp_mask);
    assert(res3 == 1);
    assert(tape_len == 2);
    assert(tape[1] == 2);

    // Push inverse OP_3: should cancel OP_2
    int res4 = peephole_push_ex(tape, &tape_len, MAX_TAPE_LEN, 3, inv_table, idemp_mask);
    assert(res4 == -1);
    assert(tape_len == 1);
    assert(tape[0] == 1);

    // Push OP_1 again: should collapse with existing tape[0] == 1
    int res5 = peephole_push_ex(tape, &tape_len, MAX_TAPE_LEN, 1, inv_table, idemp_mask);
    assert(res5 == 0);
    assert(tape_len == 1);

    printf("  -> PASS: peephole_push_ex successfully collapses P^2=P and respects NO_INVERSE=255.\n");
}

// Test 3: Loss Modes 4 & 5 (Target Matrix & Subspace Containment)
static void test_loss_target_matrix_and_subspace(void) {
    printf("[TEST 3] Testing LOSS_TARGET_MATRIX and LOSS_SUBSPACE_CONTAINMENT...\n");

    int dim = 8;
    float s[MAX_COEFFS];
    float target[MAX_COEFFS];
    memset(s, 0, sizeof(s));
    memset(target, 0, sizeof(target));

    // s = diag(1, 1, 0, 0, 0, 0, 0, 0)
    s[0 * dim + 0] = 1.0f;
    s[1 * dim + 1] = 1.0f;

    // target = diag(1, 1, 0, 0, 0, 0, 0, 0)
    target[0 * dim + 0] = 1.0f;
    target[1 * dim + 1] = 1.0f;

    // Target matrix loss should be 0.0
    float loss4_zero = loss_target_matrix(s, target, dim, 2.0f);
    assert(fabsf(loss4_zero) < 1e-6f);

    // Subspace containment loss with projector Pi = target: Pi * s = s, defect = 0
    float loss5_zero = loss_subspace_containment(s, target, dim, 2.0f);
    assert(fabsf(loss5_zero) < 1e-6f);

    // s perturbed: s[2, 2] = 1.0f
    s[2 * dim + 2] = 1.0f;
    float loss4_pert = loss_target_matrix(s, target, dim, 2.0f);
    assert(fabsf(loss4_pert - 0.5f) < 1e-5f);

    float loss5_pert = loss_subspace_containment(s, target, dim, 2.0f);
    assert(fabsf(loss5_pert - 0.5f) < 1e-5f);

    printf("  -> PASS: LOSS_TARGET_MATRIX and LOSS_SUBSPACE_CONTAINMENT compute exact algebraic defects.\n");
}

// Test 4: Monoid Problem Loading, Selective Rank Checking & Option A Black Hole Trap
static void test_monoid_env_black_hole_trap(void) {
    printf("[TEST 4] Testing Monoid Environment, Selective Rank Checks & Option A Absorbing Trap...\n");

    bool ok = load_problem_descriptor("build/problems/boolean_and_logic_monoid_dim8.bin");
    assert(ok);
    assert(GLOBAL_PROBLEM_LOADED);
    assert(GLOBAL_PROBLEM.algebra_type == ALGEBRA_MONOID);
    assert(GLOBAL_PROBLEM.target_rank == 4);
    assert(GLOBAL_PROBLEM.idempotent_mask != 0);

    Noyer env;
    init_noyer_env(&env, 0, 8, 32, 0.80f, 0.01f, 0.05f);
    env.observations = (float*)calloc(OBS_SIZE, sizeof(float));
    env.actions = (float*)calloc(1, sizeof(float));
    env.rewards = (float*)calloc(1, sizeof(float));
    env.terminals = (float*)calloc(1, sizeof(float));

    c_reset(&env);
    assert(env.current_rank == 8);
    // Verify singular_mask has bits for singular generators (OP 1, 2, 3, 4)
    assert(env.singular_mask != 0);
    assert(((env.singular_mask >> 1) & 1) == 1);
    assert(((env.singular_mask >> 4) & 1) == 1);
    // Action 6 is invertible bit swap (2, 3): not in singular mask
    assert(((env.singular_mask >> 6) & 1) == 0);

    // 1. Step invertible Action 6
    int prev_rank = env.current_rank;
    env.actions[0] = 6.0f;
    c_step(&env);
    // Rank cannot decrease on invertible action; should remain 8
    assert(env.current_rank == prev_rank);

    // 2. Step absorbing trap projector Pi_trap (OP 4, rank 2 < target_rank 4)
    c_reset(&env);
    assert(env.current_rank == 8);
    env.actions[0] = 4.0f;
    c_step(&env);

    // Option A Absorbing Trap triggers:
    // Terminal set to 1.0f, and negative penalty (-5.0 - deficit = -7.0f)
    assert(env.terminals[0] == 1.0f); // Terminated immediately!
    assert(env.rewards[0] <= -7.0f);  // Negative penalty (-5.0 - deficit = -7.0f)
    assert(fabsf(env.rewards[0] - (-7.0f)) < 1e-4f);

    free(env.observations);
    free(env.actions);
    free(env.rewards);
    free(env.terminals);

    printf("  -> PASS: Monoid environment successfully executed selective rank checks and Option A trap.\n");
}

int main(void) {
    printf("============================================================\n");
    printf("  PROJECT NOYER: Monoid & Non-Invertible Matrix Unit Tests   \n");
    printf("============================================================\n");

    test_matrix_rank_approx();
    test_peephole_idempotent_and_no_inverse();
    test_loss_target_matrix_and_subspace();
    test_monoid_env_black_hole_trap();

    printf("============================================================\n");
    printf("  ALL SEMIGROUP & MONOID UNIT TESTS PASSED SUCCESSFULLY!    \n");
    printf("============================================================\n");
    return 0;
}
