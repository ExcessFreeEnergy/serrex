#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <assert.h>
#include <math.h>
#include <string.h>

#include "noyer.h"
#include "opcodes.h"
#include "invariants.h"
#include "engine.h"
#include "rewriter.h"
#include "../ocean/noyer/noyer.h"

#define EPS_TOL 1e-5f

int main(void) {
    printf("============================================================\n");
    printf("  PUTNAM 1986 B6: Symplectic Identity Verification (d = 8)   \n");
    printf("============================================================\n");

    // 1. Load compiled problem descriptor
    bool loaded = load_problem_descriptor("build/problems/putnam_1986_b6.bin");
    assert(loaded);
    assert(GLOBAL_PROBLEM_LOADED);
    printf("[1/5] Loaded build/problems/putnam_1986_b6.bin into shared memory.\n");

    int dim = GLOBAL_PROBLEM.active_dim;
    int n = dim / 2;
    assert(dim == 8);
    assert(n == 4);

    // 2. Synthesize non-trivial symplectic frame M in Sp(8, R)
    // Word: G_13 * G_9 * G_7 * G_3 * G_1
    int word[] = {1, 3, 7, 9, 13};
    int word_len = 5;

    float M[MAX_COEFFS];
    mat_identity_f(M, dim);

    for (int w = 0; w < word_len; w++) {
        int op = word[w];
        float next_m[MAX_COEFFS];
        matmul_fast(next_m, GLOBAL_PROBLEM.generators[op], M, dim);
        memcpy(M, next_m, dim * dim * sizeof(float));
    }
    printf("[2/5] Synthesized coupled symplectic matrix M in Sp(8, R).\n");

    // 3. Extract 4x4 blocks A, B, C, D
    float A[16], B_mat[16], C[16], D[16];
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            A[i * n + j]     = M[i * dim + j];
            B_mat[i * n + j] = M[i * dim + (j + n)];
            C[i * n + j]     = M[(i + n) * dim + j];
            D[i * n + j]     = M[(i + n) * dim + (j + n)];
        }
    }

    // Verify Hypothesis 1: A * B^T is symmetric
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float sum_ab = 0.0f, sum_ba = 0.0f;
            for (int k = 0; k < n; k++) {
                sum_ab += A[i * n + k] * B_mat[j * n + k];
                sum_ba += B_mat[i * n + k] * A[j * n + k];
            }
            assert(fabsf(sum_ab - sum_ba) < EPS_TOL);
        }
    }

    // Verify Hypothesis 2: C * D^T is symmetric
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float sum_cd = 0.0f, sum_dc = 0.0f;
            for (int k = 0; k < n; k++) {
                sum_cd += C[i * n + k] * D[j * n + k];
                sum_dc += D[i * n + k] * C[j * n + k];
            }
            assert(fabsf(sum_cd - sum_dc) < EPS_TOL);
        }
    }

    // Verify Hypothesis 3: A * D^T - B * C^T = I_n
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float sum_ad = 0.0f, sum_bc = 0.0f;
            for (int k = 0; k < n; k++) {
                sum_ad += A[i * n + k] * D[j * n + k];
                sum_bc += B_mat[i * n + k] * C[j * n + k];
            }
            float val = sum_ad - sum_bc;
            float expected = (i == j) ? 1.0f : 0.0f;
            assert(fabsf(val - expected) < EPS_TOL);


        }
    }
    printf("[3/5] Verified Putnam 1986 B6 hypotheses: AB^T=BA^T, CD^T=DC^T, AD^T-BC^T=I_4.\n");

    // 4. Verify Target Identity: A^T * D - C^T * B = I_n
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float sum_atd = 0.0f, sum_ctb = 0.0f;
            for (int k = 0; k < n; k++) {
                sum_atd += A[k * n + i] * D[k * n + j];
                sum_ctb += C[k * n + i] * B_mat[k * n + j];
            }
            float val = sum_atd - sum_ctb;
            float expected = (i == j) ? 1.0f : 0.0f;
            assert(fabsf(val - expected) < EPS_TOL);
        }
    }
    printf("[4/5] Verified target identity A^T * D - C^T * B = I_4 to machine precision (< 1e-5).\n");

    // 5. Noyer Step-by-Step Lie Group Untangling
    printf("[5/5] Executing step-by-step un-scrambling trajectory:\n");
    float S[MAX_COEFFS];
    memcpy(S, M, dim * dim * sizeof(float));

    float initial_loss = compute_loss(LOSS_SYMPLECTIC_IDENTITY, S, NULL, NULL, dim, (float)dim);
    printf("      Step 0: Initial Loss = %.6f\n", initial_loss);
    assert(initial_loss > 0.1f);

    // Apply inverse sequence in reverse order: inv(13), inv(9), inv(7), inv(3), inv(1)
    int solve_ops[] = {
        GLOBAL_PROBLEM.inverse_table[13],
        GLOBAL_PROBLEM.inverse_table[9],
        GLOBAL_PROBLEM.inverse_table[7],
        GLOBAL_PROBLEM.inverse_table[3],
        GLOBAL_PROBLEM.inverse_table[1]
    };

    float prev_loss = initial_loss;
    for (int step = 0; step < 5; step++) {
        int op = solve_ops[step];
        float next_s[MAX_COEFFS];
        matmul_fast(next_s, GLOBAL_PROBLEM.generators[op], S, dim);
        memcpy(S, next_s, dim * dim * sizeof(float));

        float cur_loss = compute_loss(LOSS_SYMPLECTIC_IDENTITY, S, NULL, NULL, dim, (float)dim);
        float delta = prev_loss - cur_loss;
        printf("      Step %d: Action = G_%-2d | Loss = %.6f | Delta = %+.6f\n",
               step + 1, op, cur_loss, delta);
        prev_loss = cur_loss;
    }

    assert(prev_loss < 1e-6f);
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            float expected = (i == j) ? 1.0f : 0.0f;
            assert(fabsf(S[i * dim + j] - expected) < EPS_TOL);
        }
    }

    printf("============================================================\n");
    printf("  PUTNAM 1986 B6 PASSED: Identity frame restored to 0.00000000!\n");
    printf("============================================================\n");
    return 0;
}
