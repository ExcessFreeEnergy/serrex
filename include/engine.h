#ifndef NOYER_ENGINE_H
#define NOYER_ENGINE_H

#include "noyer_core.h"
#include <immintrin.h>

#ifdef __cplusplus
extern "C" {
#endif

// Fast AVX2/FMA unrolled 8x8 matrix multiplication: out = a * b
void matmul8x8_avx2(float* restrict out, const float* restrict a, const float* restrict b);

// Fast AVX2/FMA unrolled 16x16 matrix multiplication: out = a * b
void matmul16x16_avx2(float* restrict out, const float* restrict a, const float* restrict b);

// Generic matrix multiplication for arbitrary dim: out = a * b
void matmul_generic(float* restrict out, const float* restrict a, const float* restrict b, int dim);

// Universal dispatcher: chooses AVX2 if dim == 8 or dim == 16, else generic
static inline void matmul_fast(float* restrict out, const float* restrict a, const float* restrict b, int dim) {
#if defined(__AVX2__) && defined(__FMA__)
    if (dim == 8) {
        matmul8x8_avx2(out, a, b);
        return;
    }
    if (dim == 16) {
        matmul16x16_avx2(out, a, b);
        return;
    }
#endif
    matmul_generic(out, a, b, dim);
}

// Step transformation dispatch:
// For TRANSFORM_CONJUGACY_PAIR: (A, B) -> (g * A * g_inv, g * B * g_inv)
// For TRANSFORM_LEFT_MULT: S -> g * S
void apply_group_action(
    float* mat_a,
    float* mat_b,
    const float* gen,
    const float* gen_inv,
    int dim,
    TransformType transform_type
);

#ifdef __cplusplus
}
#endif

#endif // NOYER_ENGINE_H
