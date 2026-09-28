#include "engine.h"
#include <string.h>

#if defined(__AVX2__) && defined(__FMA__)
void matmul8x8_avx2(float* restrict out, const float* restrict a, const float* restrict b) {
    // Load all 8 rows of matrix B into 8 YMM registers
    __m256 b0 = _mm256_loadu_ps(b + 0 * 8);
    __m256 b1 = _mm256_loadu_ps(b + 1 * 8);
    __m256 b2 = _mm256_loadu_ps(b + 2 * 8);
    __m256 b3 = _mm256_loadu_ps(b + 3 * 8);
    __m256 b4 = _mm256_loadu_ps(b + 4 * 8);
    __m256 b5 = _mm256_loadu_ps(b + 5 * 8);
    __m256 b6 = _mm256_loadu_ps(b + 6 * 8);
    __m256 b7 = _mm256_loadu_ps(b + 7 * 8);

    // Buffer to avoid aliasing if out == a or out == b
    float res[64] __attribute__((aligned(32)));

    for (int i = 0; i < 8; i++) {
        const float* a_row = a + i * 8;
        __m256 c = _mm256_mul_ps(_mm256_set1_ps(a_row[0]), b0);
        c = _mm256_fmadd_ps(_mm256_set1_ps(a_row[1]), b1, c);
        c = _mm256_fmadd_ps(_mm256_set1_ps(a_row[2]), b2, c);
        c = _mm256_fmadd_ps(_mm256_set1_ps(a_row[3]), b3, c);
        c = _mm256_fmadd_ps(_mm256_set1_ps(a_row[4]), b4, c);
        c = _mm256_fmadd_ps(_mm256_set1_ps(a_row[5]), b5, c);
        c = _mm256_fmadd_ps(_mm256_set1_ps(a_row[6]), b6, c);
        c = _mm256_fmadd_ps(_mm256_set1_ps(a_row[7]), b7, c);
        _mm256_storeu_ps(res + i * 8, c);
    }

    memcpy(out, res, 64 * sizeof(float));
}

void matmul16x16_avx2(float* restrict out, const float* restrict a, const float* restrict b) {
    float res[256] __attribute__((aligned(32)));

    for (int i = 0; i < 16; i++) {
        const float* a_row = a + i * 16;
        __m256 acc_lo = _mm256_setzero_ps();
        __m256 acc_hi = _mm256_setzero_ps();

        for (int k = 0; k < 16; k++) {
            __m256 a_val = _mm256_set1_ps(a_row[k]);
            __m256 b_lo = _mm256_loadu_ps(b + k * 16 + 0);
            __m256 b_hi = _mm256_loadu_ps(b + k * 16 + 8);
            acc_lo = _mm256_fmadd_ps(a_val, b_lo, acc_lo);
            acc_hi = _mm256_fmadd_ps(a_val, b_hi, acc_hi);
        }

        _mm256_storeu_ps(res + i * 16 + 0, acc_lo);
        _mm256_storeu_ps(res + i * 16 + 8, acc_hi);
    }

    memcpy(out, res, 256 * sizeof(float));
}
#endif

void matmul_generic(float* restrict out, const float* restrict a, const float* restrict b, int dim) {
    float res[MAX_COEFFS];
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            float sum = 0.0f;
            for (int k = 0; k < dim; k++) {
                sum += a[i * dim + k] * b[k * dim + j];
            }
            res[i * dim + j] = sum;
        }
    }
    memcpy(out, res, dim * dim * sizeof(float));
}

void apply_group_action(
    float* mat_a,
    float* mat_b,
    const float* gen,
    const float* gen_inv,
    int dim,
    TransformType transform_type
) {
    float tmp[MAX_COEFFS];
    if (transform_type == TRANSFORM_LEFT_MULT) {
        // S -> gen * S
        matmul_fast(tmp, gen, mat_a, dim);
        memcpy(mat_a, tmp, dim * dim * sizeof(float));
    } else {
        // TRANSFORM_CONJUGACY_PAIR:
        // A -> gen * A * gen_inv
        // B -> gen * B * gen_inv
        matmul_fast(tmp, gen, mat_a, dim);
        matmul_fast(mat_a, tmp, gen_inv, dim);

        matmul_fast(tmp, gen, mat_b, dim);
        matmul_fast(mat_b, tmp, gen_inv, dim);
    }
}
