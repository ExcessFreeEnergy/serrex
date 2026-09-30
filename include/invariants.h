#ifndef NOYER_INVARIANTS_H
#define NOYER_INVARIANTS_H

#include "noyer_core.h"
#include <math.h>
#include <string.h>

#define DEFAULT_SOLVE_THRESHOLD 1e-3f

// Frobenius norm squared: sum of squares of all entries
static inline float frobenius_norm_sq(const float* m, int dim) {
    float sum = 0.0f;
    int total = dim * dim;
    for (int i = 0; i < total; i++) {
        sum += m[i] * m[i];
    }
    return sum;
}

// Strictly lower-triangular Frobenius norm squared: sum_{i > j} M_{i, j}^2
static inline float lower_triangular_norm_sq(const float* m, int dim) {
    float sum = 0.0f;
    for (int i = 1; i < dim; i++) {
        int row_offset = i * dim;
        for (int j = 0; j < i; j++) {
            float val = m[row_offset + j];
            sum += val * val;
        }
    }
    return sum;
}

// Normalized Solvability Loss for Lie pair (A, B):
// L = (||lower_tri(A)||^2 + ||lower_tri(B)||^2) / (1 + ||A_0||^2 + ||B_0||^2)
static inline float loss_lie_solvability(const float* a, const float* b, int dim, float base_norm) {
    float l_a = lower_triangular_norm_sq(a, dim);
    float l_b = lower_triangular_norm_sq(b, dim);
    float denom = 1.0f + base_norm;
    return (l_a + l_b) / denom;
}

// Symplectic Defect norm squared: ||S^T * J * S - J||_F^2
// For S in R^{d x d} with d = 2n, J = [ 0  I_n ]
//                                    [ -I_n  0 ]
static inline float symplectic_defect_sq(const float* s, int dim) {
    int n = dim / 2;
    float defect_sum = 0.0f;

    // (S^T * J * S)_{i, k} = sum_{a=0}^{n-1} (S_{a, i} * S_{a+n, k} - S_{a+n, i} * S_{a, k})
    for (int i = 0; i < dim; i++) {
        for (int k = 0; k < dim; k++) {
            float st_j_s = 0.0f;
            for (int a = 0; a < n; a++) {
                st_j_s += s[a * dim + i] * s[(a + n) * dim + k] - s[(a + n) * dim + i] * s[a * dim + k];
            }

            // Expected J_{i, k}
            float expected_j = 0.0f;
            if (i < n && k == i + n) {
                expected_j = 1.0f;
            } else if (i >= n && k == i - n) {
                expected_j = -1.0f;
            }

            float diff = st_j_s - expected_j;
            defect_sum += diff * diff;
        }
    }
    return defect_sum;
}

// Normalized Symplectic Identity Match Loss:
// L = ||S - I_d||_F^2 / d
static inline float loss_symplectic_identity(const float* s, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; i++) {
        int row_offset = i * dim;
        for (int j = 0; j < dim; j++) {
            float val = s[row_offset + j];
            if (i == j) {
                val -= 1.0f;
            }
            sum += val * val;
        }
    }
    return sum / (float)dim;
}

// Invariant Subspace Loss: ||(I - Pi) * S * Pi||_F^2
// target_mask stores projection Pi
static inline float loss_invariant_subspace(const float* s, const float* pi, int dim) {
    // Temp buffer for S * Pi
    float s_pi[MAX_COEFFS];
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            float sum = 0.0f;
            for (int k = 0; k < dim; k++) {
                sum += s[i * dim + k] * pi[k * dim + j];
            }
            s_pi[i * dim + j] = sum;
        }
    }

    // Now compute (I - Pi) * (S * Pi) and sum its squared Frobenius norm
    float leak_sum = 0.0f;
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            float sum = 0.0f;
            for (int k = 0; k < dim; k++) {
                float i_minus_pi = (i == k ? 1.0f : 0.0f) - pi[i * dim + k];
                sum += i_minus_pi * s_pi[k * dim + j];
            }
            leak_sum += sum * sum;
        }
    }
    return leak_sum / (float)dim;
}

// Simultaneous Spectral Diagonalization Loss: (||off_diag(A)||_F^2 + ||off_diag(B)||_F^2) / base_norm
static inline float loss_spectral_diagonal(const float* a, const float* b, int dim, float base_norm) {
    float off_sum = 0.0f;
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            if (i != j) {
                float va = a[i * dim + j];
                off_sum += va * va;
                if (b) {
                    float vb = b[i * dim + j];
                    off_sum += vb * vb;
                }
            }
        }
    }
    return off_sum / (base_norm > 1e-6f ? base_norm : 1.0f);
}

// Unified loss dispatcher
static inline float compute_loss(int loss_mode, const float* mat_a, const float* mat_b, const float* target_mask, int dim, float base_norm) {
    switch (loss_mode) {
        case LOSS_LIE_SOLVABILITY:
            return loss_lie_solvability(mat_a, mat_b, dim, base_norm);
        case LOSS_SYMPLECTIC_IDENTITY:
            return loss_symplectic_identity(mat_a, dim);
        case LOSS_INVARIANT_SUBSPACE:
            return loss_invariant_subspace(mat_a, target_mask, dim);
        case LOSS_SPECTRAL_DIAGONAL:
            return loss_spectral_diagonal(mat_a, mat_b, dim, base_norm);
        default:
            return 0.0f;
    }
}

// Fast second-order Cartan geodesic distance proxy: (1/4) * ||M^T * M - I||_F^2
static inline float cartan_geodesic_proxy_sq(const float* m, int dim) {
    float sum_sq = 0.0f;
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            float mt_m = 0.0f;
            for (int k = 0; k < dim; k++) {
                mt_m += m[k * dim + i] * m[k * dim + j];
            }
            float diff = (i == j) ? (mt_m - 1.0f) : mt_m;
            sum_sq += diff * diff;
        }
    }
    return 0.25f * sum_sq;
}

// Total optimization loss combining algebraic defect and Riemannian geodesic regularization:
// L_total = L_defect + lambda_geo * d_proxy^2
static inline float compute_total_loss(int loss_mode, const float* mat_a, const float* mat_b, const float* target_mask, int dim, float base_norm, float geo_weight, int transform_type) {
    float defect = compute_loss(loss_mode, mat_a, mat_b, target_mask, dim, base_norm);
    if (geo_weight <= 0.0f) {
        return defect;
    }
    float geo_sq = 0.0f;
    if (transform_type == TRANSFORM_LEFT_MULT || loss_mode == LOSS_SYMPLECTIC_IDENTITY) {
        geo_sq = cartan_geodesic_proxy_sq(mat_a, dim);
    }
    return defect + geo_weight * geo_sq;
}

// Scale-invariant log-ratio progress reward helper:
// R = ln((L(S_t) + eps) / (L(S_{t+1}) + eps)) - c_step
static inline float compute_log_ratio_reward(float prev_loss, float current_loss, float step_penalty) {
    float num = (prev_loss > 0.0f ? prev_loss : 0.0f) + LOG_REWARD_EPS;
    float den = (current_loss > 0.0f ? current_loss : 0.0f) + LOG_REWARD_EPS;
    return logf(num / den) - step_penalty;
}

// Scale-invariant candidate log-ratio delta helper:
// delta_k = ln((L(S_t) + eps) / (L_k + eps))
static inline float compute_log_candidate_delta(float current_loss, float cand_loss) {
    float num = (current_loss > 0.0f ? current_loss : 0.0f) + LOG_REWARD_EPS;
    float den = (cand_loss > 0.0f ? cand_loss : 0.0f) + LOG_REWARD_EPS;
    return logf(num / den);
}

// Algebraic manifold dilation checker: ||M||_F^2 / ||M_0||_F^2 > MAX_DILATION_RATIO^2
static inline bool is_manifold_dilated(const float* mat, int dim, float base_norm) {
    float f_norm = frobenius_norm_sq(mat, dim);
    float ref_norm = (base_norm > 1e-6f ? base_norm : (float)dim);
    return f_norm > (MAX_DILATION_RATIO * MAX_DILATION_RATIO * ref_norm);
}

#endif // NOYER_INVARIANTS_H
