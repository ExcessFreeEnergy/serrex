#include "noyer.h"

// ---------------------------------------------------------------------------
// Global Problem State
// ---------------------------------------------------------------------------
ProblemDescriptor GLOBAL_PROBLEM;
volatile bool GLOBAL_PROBLEM_LOADED = false;
static char ACTIVE_PROBLEM_PATH[256] = "";

// ---------------------------------------------------------------------------
// High-Throughput Matrix Engine (AVX2 + Generic)
// ---------------------------------------------------------------------------
void mat_identity_f(float* m, int dim) {
    memset(m, 0, dim * dim * sizeof(float));
    for (int i = 0; i < dim; i++) m[i * dim + i] = 1.0f;
}

void mat_identity_d(double* m, int dim) {
    memset(m, 0, dim * dim * sizeof(double));
    for (int i = 0; i < dim; i++) m[i * dim + i] = 1.0;
}

#if defined(__AVX2__) && defined(__FMA__)
void matmul8x8_avx2(float* restrict out, const float* restrict a, const float* restrict b) {
    __m256 b0 = _mm256_loadu_ps(b + 0);
    __m256 b1 = _mm256_loadu_ps(b + 8);
    __m256 b2 = _mm256_loadu_ps(b + 16);
    __m256 b3 = _mm256_loadu_ps(b + 24);
    __m256 b4 = _mm256_loadu_ps(b + 32);
    __m256 b5 = _mm256_loadu_ps(b + 40);
    __m256 b6 = _mm256_loadu_ps(b + 48);
    __m256 b7 = _mm256_loadu_ps(b + 56);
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
            acc_lo = _mm256_fmadd_ps(a_val, _mm256_loadu_ps(b + k * 16 + 0), acc_lo);
            acc_hi = _mm256_fmadd_ps(a_val, _mm256_loadu_ps(b + k * 16 + 8), acc_hi);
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
            for (int k = 0; k < dim; k++) sum += a[i * dim + k] * b[k * dim + j];
            res[i * dim + j] = sum;
        }
    }
    memcpy(out, res, dim * dim * sizeof(float));
}

void matmul_d(double* out, const double* a, const double* b, int dim) {
    double temp[MAX_COEFFS];
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            double sum = 0.0;
            for (int k = 0; k < dim; k++) sum += a[i * dim + k] * b[k * dim + j];
            temp[i * dim + j] = sum;
        }
    }
    memcpy(out, temp, dim * dim * sizeof(double));
}

void apply_group_action(float* mat_a, float* mat_b, const float* gen, const float* gen_inv, int dim, TransformType transform_type) {
    float tmp[MAX_COEFFS];
    if (transform_type == TRANSFORM_LEFT_MULT) {
        matmul_fast(tmp, gen, mat_a, dim);
        memcpy(mat_a, tmp, dim * dim * sizeof(float));
    } else {
        if (!gen_inv) return;
        matmul_fast(tmp, gen, mat_a, dim);
        matmul_fast(mat_a, tmp, gen_inv, dim);
        matmul_fast(tmp, gen, mat_b, dim);
        matmul_fast(mat_b, tmp, gen_inv, dim);
    }
}

static inline const float* get_gen_inv_safe(const ProblemDescriptor* prob, int op) {
    if (!prob || op < 0 || op >= NUM_OPCODES) return NULL;
    uint8_t inv_op = prob->inverse_table[op];
    if (inv_op >= NUM_OPCODES || inv_op == NO_INVERSE) return NULL;
    return prob->generators[inv_op];
}

int matrix_rank_approx(const float* mat, int dim, float tol) {
    float a[MAX_COEFFS];
    int total = dim * dim;
    for (int i = 0; i < total; i++) a[i] = mat[i];
    int rank = 0;
    for (int col = 0; col < dim; col++) {
        int pivot_row = rank;
        float max_val = fabsf(a[pivot_row * dim + col]);
        for (int row = rank + 1; row < dim; row++) {
            float val = fabsf(a[row * dim + col]);
            if (val > max_val) {
                max_val = val;
                pivot_row = row;
            }
        }
        if (max_val <= tol) continue;
        if (pivot_row != rank) {
            for (int c = col; c < dim; c++) {
                float tmp = a[rank * dim + c];
                a[rank * dim + c] = a[pivot_row * dim + c];
                a[pivot_row * dim + c] = tmp;
            }
        }
        float pivot = a[rank * dim + col];
        for (int row = rank + 1; row < dim; row++) {
            float factor = a[row * dim + col] / pivot;
            a[row * dim + col] = 0.0f;
            for (int c = col + 1; c < dim; c++) {
                a[row * dim + c] -= factor * a[rank * dim + c];
            }
        }
        rank++;
        if (rank == dim) break;
    }
    return rank;
}

// ---------------------------------------------------------------------------
// Invariants, Norms, & Loss Functions
// ---------------------------------------------------------------------------
float frobenius_norm_sq(const float* m, int dim) {
    float sum = 0.0f;
    int total = dim * dim;
    for (int i = 0; i < total; i++) sum += m[i] * m[i];
    return sum;
}

float lower_triangular_norm_sq(const float* m, int dim) {
    float sum = 0.0f;
    for (int i = 1; i < dim; i++) {
        int offset = i * dim;
        for (int j = 0; j < i; j++) { float val = m[offset + j]; sum += val * val; }
    }
    return sum;
}

float loss_lie_solvability(const float* a, const float* b, int dim, float base_norm) {
    return (lower_triangular_norm_sq(a, dim) + lower_triangular_norm_sq(b, dim)) / (1.0f + base_norm);
}

float symplectic_defect_sq(const float* s, int dim) {
    int n = dim / 2;
    float defect = 0.0f;
    for (int i = 0; i < dim; i++) {
        for (int k = 0; k < dim; k++) {
            float st_j_s = 0.0f;
            for (int a = 0; a < n; a++) {
                st_j_s += s[a * dim + i] * s[(a + n) * dim + k] - s[(a + n) * dim + i] * s[a * dim + k];
            }
            float expected_j = 0.0f;
            if (i < n && k == i + n) expected_j = 1.0f;
            else if (i >= n && k == i - n) expected_j = -1.0f;
            float diff = st_j_s - expected_j;
            defect += diff * diff;
        }
    }
    return defect;
}

float loss_symplectic_identity(const float* s, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            float diff = s[i * dim + j] - (i == j ? 1.0f : 0.0f);
            sum += diff * diff;
        }
    }
    return sum / (float)dim;
}

float loss_invariant_subspace(const float* s, const float* pi, int dim) {
    float s_pi[MAX_COEFFS];
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            float sum = 0.0f;
            for (int k = 0; k < dim; k++) sum += s[i * dim + k] * pi[k * dim + j];
            s_pi[i * dim + j] = sum;
        }
    }
    float defect = 0.0f;
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            float pi_s_pi = 0.0f;
            for (int k = 0; k < dim; k++) pi_s_pi += pi[i * dim + k] * s_pi[k * dim + j];
            float diff = s_pi[i * dim + j] - pi_s_pi;
            defect += diff * diff;
        }
    }
    return defect / (float)dim;
}

float loss_spectral_diagonal(const float* a, const float* b, int dim, float base_norm) {
    float sum = 0.0f;
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            if (i != j) {
                sum += a[i * dim + j] * a[i * dim + j];
                if (b) sum += b[i * dim + j] * b[i * dim + j];
            }
        }
    }
    return sum / (base_norm > 0.0f ? base_norm : (float)dim);
}

float loss_target_matrix(const float* s, const float* target, int dim, float base_norm) {
    float sum = 0.0f;
    int total = dim * dim;
    for (int i = 0; i < total; i++) {
        float diff = s[i] - target[i];
        sum += diff * diff;
    }
    return sum / (base_norm > 0.0f ? base_norm : (float)dim);
}

float loss_subspace_containment(const float* s, const float* pi, int dim, float base_norm) {
    float defect = 0.0f;
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            float pi_s = 0.0f;
            for (int k = 0; k < dim; k++) {
                pi_s += pi[i * dim + k] * s[k * dim + j];
            }
            float diff = s[i * dim + j] - pi_s;
            defect += diff * diff;
        }
    }
    return defect / (base_norm > 0.0f ? base_norm : (float)dim);
}

float compute_loss(LossMode mode, const float* a, const float* b, const float* target_mask, int dim, float base_norm) {
    switch (mode) {
        case LOSS_LIE_SOLVABILITY:      return loss_lie_solvability(a, b, dim, base_norm);
        case LOSS_SYMPLECTIC_IDENTITY:  return loss_symplectic_identity(a, dim);
        case LOSS_INVARIANT_SUBSPACE:   return loss_invariant_subspace(a, target_mask, dim);
        case LOSS_SPECTRAL_DIAGONAL:    return loss_spectral_diagonal(a, b, dim, base_norm);
        case LOSS_TARGET_MATRIX:        return loss_target_matrix(a, target_mask, dim, base_norm);
        case LOSS_SUBSPACE_CONTAINMENT: return loss_subspace_containment(a, target_mask, dim, base_norm);
        default:                        return loss_lie_solvability(a, b, dim, base_norm);
    }
}

float compute_total_loss(LossMode mode, const float* a, const float* b, const float* target_mask, int dim, float base_norm, float geo_weight, TransformType transform_type) {
    float defect = compute_loss(mode, a, b, target_mask, dim, base_norm);
    if (geo_weight <= 0.0f) return defect;
    if (mode == LOSS_TARGET_MATRIX || mode == LOSS_SUBSPACE_CONTAINMENT) return defect;
    float geo = 0.0f;
    if (transform_type == TRANSFORM_LEFT_MULT) {
        geo = loss_symplectic_identity(a, dim);
    } else {
        float f_a = frobenius_norm_sq(a, dim);
        float f_b = b ? frobenius_norm_sq(b, dim) : 0.0f;
        geo = fabsf((f_a + f_b) - base_norm) / (1.0f + base_norm);
    }
    return defect + geo_weight * geo;
}

bool is_manifold_dilated(const float* s, int dim, float base_norm) {
    float norm = frobenius_norm_sq(s, dim);
    float limit = (base_norm > 0.0f) ? (base_norm * MAX_DILATION_RATIO * MAX_DILATION_RATIO) : (MAX_DIM * MAX_DILATION_RATIO * MAX_DILATION_RATIO);
    return norm > limit;
}

float compute_log_ratio_reward(float prev_loss, float current_loss, float step_penalty) {
    float r = logf((prev_loss + LOG_REWARD_EPS) / (current_loss + LOG_REWARD_EPS));
    return r - step_penalty;
}

float compute_log_candidate_delta(float current_loss, float cand_loss) {
    return logf((current_loss + LOG_REWARD_EPS) / (cand_loss + LOG_REWARD_EPS));
}

// ---------------------------------------------------------------------------
// Online Peephole Word Rewriter
// ---------------------------------------------------------------------------
int peephole_push_ex(uint8_t* tape, int* tape_len, int max_len, uint8_t op, const uint8_t* inv_table, uint16_t idempotent_mask) {
    if (op == OP_NOOP) return 0;
    if (*tape_len > 0) {
        uint8_t prev = tape[*tape_len - 1];
        if (prev == op && (idempotent_mask & (1 << op))) {
            return 0; // Idempotent collapse: P^2 = P
        }
        if (inv_table && prev < NUM_OPCODES && inv_table[prev] != NO_INVERSE && inv_table[prev] == op) {
            (*tape_len)--;
            return -1; // Inverse pair cancellation: G * G_inv = I
        }
    }
    if (*tape_len < max_len) {
        tape[(*tape_len)++] = op;
        return 1;
    }
    return 0;
}

int peephole_push(uint8_t* tape, int* tape_len, int max_len, uint8_t op, const uint8_t* inv_table) {
    return peephole_push_ex(tape, tape_len, max_len, op, inv_table, 0);
}

// ---------------------------------------------------------------------------
// Synthetic Generator Fallbacks & Problem Loading
// ---------------------------------------------------------------------------
const uint8_t INVERSE_TABLE_SOLVABLE[NUM_OPCODES] = {
    0, 3, 4, 1, 2, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13
};
const uint8_t INVERSE_TABLE_SYMPLECTIC[NUM_OPCODES] = {
    0, 3, 4, 1, 2, 6, 5, 8, 7, 10, 9, 11, 12, 14, 13
};

void generate_solvable_isa(float generators[NUM_OPCODES][MAX_COEFFS], uint8_t inverse_table[NUM_OPCODES], int dim, float alpha) {
    memcpy(inverse_table, INVERSE_TABLE_SOLVABLE, NUM_OPCODES);
    for (int op = 0; op < NUM_OPCODES; op++) mat_identity_f(generators[op], dim);
    int half = dim / 2;
    float ea = expf(alpha), e_inv = expf(-alpha);

    generators[1][0 * dim + 1] += 1.0f; // Transv 01+
    generators[2][1 * dim + 0] += 1.0f; // Transv 10+
    generators[3][0 * dim + 1] -= 1.0f; // Transv 01-
    generators[4][1 * dim + 0] -= 1.0f; // Transv 10-

    generators[5][0 * dim + 0] = 0.0f; generators[5][1 * dim + 1] = 0.0f;
    generators[5][0 * dim + 1] = 1.0f; generators[5][1 * dim + 0] = -1.0f; // SignedSwap 01
    generators[6][0 * dim + 0] = 0.0f; generators[6][1 * dim + 1] = 0.0f;
    generators[6][0 * dim + 1] = -1.0f; generators[6][1 * dim + 0] = 1.0f; // SignedSwap 01 inv

    generators[7][0 * dim + 0] = 0.0f; generators[7][half * dim + half] = 0.0f;
    generators[7][0 * dim + half] = 1.0f; generators[7][half * dim + 0] = -1.0f;
    generators[8][0 * dim + 0] = 0.0f; generators[8][half * dim + half] = 0.0f;
    generators[8][0 * dim + half] = -1.0f; generators[8][half * dim + 0] = 1.0f;

    float cos_a = cosf(alpha), sin_a = sinf(alpha);
    generators[9][0 * dim + 0] = cos_a; generators[9][0 * dim + 1] = -sin_a;
    generators[9][1 * dim + 0] = sin_a; generators[9][1 * dim + 1] = cos_a;
    generators[10][0 * dim + 0] = cos_a; generators[10][0 * dim + 1] = sin_a;
    generators[10][1 * dim + 0] = -sin_a; generators[10][1 * dim + 1] = cos_a;

    generators[11][0 * dim + 0] = ea; generators[11][1 * dim + 1] = e_inv;
    generators[12][0 * dim + 0] = e_inv; generators[12][1 * dim + 1] = ea;
    generators[13][(dim - 2) * dim + (dim - 2)] = ea; generators[13][(dim - 1) * dim + (dim - 1)] = e_inv;
    generators[14][(dim - 2) * dim + (dim - 2)] = e_inv; generators[14][(dim - 1) * dim + (dim - 1)] = ea;
}

void generate_symplectic_isa(float generators[NUM_OPCODES][MAX_COEFFS], uint8_t inverse_table[NUM_OPCODES], int dim, float alpha) {
    memcpy(inverse_table, INVERSE_TABLE_SYMPLECTIC, NUM_OPCODES);
    for (int op = 0; op < NUM_OPCODES; op++) mat_identity_f(generators[op], dim);
    int n = dim / 2;
    int half_n = n / 2;
    float ea = expf(alpha), e_inv = expf(-alpha);

    generators[1][0 * dim + 1] += 1.0f; generators[1][(n + 1) * dim + n] -= 1.0f;
    generators[2][1 * dim + 0] += 1.0f; generators[2][n * dim + (n + 1)] -= 1.0f;
    generators[3][0 * dim + 1] -= 1.0f; generators[3][(n + 1) * dim + n] += 1.0f;
    generators[4][1 * dim + 0] -= 1.0f; generators[4][n * dim + (n + 1)] += 1.0f;

    generators[5][n * dim + 0] += 1.0f;
    generators[6][n * dim + 0] -= 1.0f;
    generators[7][0 * dim + n] += 1.0f;
    generators[8][0 * dim + n] -= 1.0f;

    generators[9][0 * dim + 0] = 0.0f; generators[9][n * dim + n] = 0.0f;
    generators[9][n * dim + 0] = 1.0f; generators[9][0 * dim + n] = -1.0f;
    generators[10][0 * dim + 0] = 0.0f; generators[10][n * dim + n] = 0.0f;
    generators[10][n * dim + 0] = -1.0f; generators[10][0 * dim + n] = 1.0f;

    generators[11][0 * dim + 0] = 0.0f; generators[11][1 * dim + 1] = 0.0f;
    generators[11][0 * dim + 1] = 1.0f; generators[11][1 * dim + 0] = 1.0f;
    generators[11][n * dim + n] = 0.0f; generators[11][(n + 1) * dim + (n + 1)] = 0.0f;
    generators[11][n * dim + (n + 1)] = 1.0f; generators[11][(n + 1) * dim + n] = 1.0f;

    generators[12][0 * dim + 0] = 0.0f; generators[12][half_n * dim + half_n] = 0.0f;
    generators[12][0 * dim + half_n] = 1.0f; generators[12][half_n * dim + 0] = 1.0f;
    generators[12][n * dim + n] = 0.0f; generators[12][(n + half_n) * dim + (n + half_n)] = 0.0f;
    generators[12][n * dim + (n + half_n)] = 1.0f; generators[12][(n + half_n) * dim + n] = 1.0f;

    generators[13][0 * dim + 0] = ea; generators[13][n * dim + n] = e_inv;
    generators[14][0 * dim + 0] = e_inv; generators[14][n * dim + n] = ea;
}

bool load_problem_descriptor(const char* filename) {
    if (!filename || strlen(filename) == 0) return false;
    if (GLOBAL_PROBLEM_LOADED && strncmp(ACTIVE_PROBLEM_PATH, filename, 255) == 0) return true;
    FILE* f = fopen(filename, "rb");
    if (!f) { fprintf(stderr, "[Noyer] Failed to open problem file: %s\n", filename); return false; }
    size_t r = fread(&GLOBAL_PROBLEM, sizeof(ProblemDescriptor), 1, f);
    fclose(f);
    if (r != 1) return false;
    strncpy(ACTIVE_PROBLEM_PATH, filename, 255);
    ACTIVE_PROBLEM_PATH[255] = '\0';
    GLOBAL_PROBLEM_LOADED = true;
    printf("[Noyer] Loaded problem descriptor '%s' (Dim %d, Mode %d, Bench %d, Inst %d, %zu bytes)\n",
           filename, (int)GLOBAL_PROBLEM.active_dim, (int)GLOBAL_PROBLEM.loss_mode,
           (int)GLOBAL_PROBLEM.benchmark_id, (int)GLOBAL_PROBLEM.is_instance, sizeof(ProblemDescriptor));
    return true;
}

void init_global_problem_default(int benchmark_id, int dim, int max_steps) {
    if (GLOBAL_PROBLEM_LOADED) return;
    int d = (dim > 0 && dim <= NOYER_DIM && dim % 2 == 0) ? dim : 8;
    memset(&GLOBAL_PROBLEM, 0, sizeof(ProblemDescriptor));
    GLOBAL_PROBLEM.problem_id = benchmark_id + 1;
    GLOBAL_PROBLEM.active_dim = (uint8_t)d;
    GLOBAL_PROBLEM.max_steps = (uint8_t)((max_steps > 0) ? max_steps : 64);
    GLOBAL_PROBLEM.num_opcodes = NUM_OPCODES;
    GLOBAL_PROBLEM.benchmark_id = (uint8_t)benchmark_id;
    mat_identity_f(GLOBAL_PROBLEM.state_a, d);
    mat_identity_f(GLOBAL_PROBLEM.state_b, d);
    mat_identity_f(GLOBAL_PROBLEM.target_mask, d);

    if (benchmark_id == 0) {
        GLOBAL_PROBLEM.transform_type = TRANSFORM_CONJUGACY_PAIR;
        GLOBAL_PROBLEM.loss_mode = LOSS_LIE_SOLVABILITY;
        generate_solvable_isa(GLOBAL_PROBLEM.generators, GLOBAL_PROBLEM.inverse_table, d, TORUS_ALPHA);
        memset(GLOBAL_PROBLEM.state_a, 0, d * d * sizeof(float));
        for (int i = 0; i < d - 1; i++) GLOBAL_PROBLEM.state_a[i * d + (i + 1)] = 1.0f;
        memset(GLOBAL_PROBLEM.state_b, 0, d * d * sizeof(float));
        for (int i = 0; i < d; i++) GLOBAL_PROBLEM.state_b[i * d + i] = (float)(d - 1 - i);
        GLOBAL_PROBLEM.base_norm = frobenius_norm_sq(GLOBAL_PROBLEM.state_a, d) + frobenius_norm_sq(GLOBAL_PROBLEM.state_b, d);
    } else {
        GLOBAL_PROBLEM.transform_type = TRANSFORM_LEFT_MULT;
        GLOBAL_PROBLEM.loss_mode = LOSS_SYMPLECTIC_IDENTITY;
        generate_symplectic_isa(GLOBAL_PROBLEM.generators, GLOBAL_PROBLEM.inverse_table, d, TORUS_ALPHA);
        int n = d / 2;
        memset(GLOBAL_PROBLEM.state_b, 0, d * d * sizeof(float));
        for (int i = 0; i < n; i++) {
            GLOBAL_PROBLEM.state_b[i * d + (i + n)] = 1.0f;
            GLOBAL_PROBLEM.state_b[(i + n) * d + i] = -1.0f;
        }
        GLOBAL_PROBLEM.base_norm = (float)d;
    }
    GLOBAL_PROBLEM_LOADED = true;
}

// ---------------------------------------------------------------------------
// Homotopy Scramble & ADR Curriculum
// ---------------------------------------------------------------------------
int generate_scramble_tape(uint8_t* tape, float lambda, int max_k, const uint8_t* inv_table, int num_opcodes, unsigned int* rng) {
    if (max_k <= 0) return 0;
    if (lambda < 0.0f) lambda = 0.0f;
    if (lambda > 1.0f) lambda = 1.0f;
    int k = 1 + (int)floorf(lambda * (float)(max_k - 1));
    if (k > max_k) k = max_k;
    if (k < 1) k = 1;

    uint8_t prev_op = OP_NOOP;
    for (int i = 0; i < k; i++) {
        uint8_t op;
        int attempts = 0;
        do {
            *rng = (*rng * 1664525u) + 1013904223u;
            op = 1 + ((*rng >> 16) % (num_opcodes - 1));
            attempts++;
        } while (attempts < 10 && prev_op != OP_NOOP && op == inv_table[prev_op]);
        tape[i] = op;
        prev_op = op;
    }
    return k;
}

int generate_optimal_solution(const uint8_t* scramble_tape, int k, const uint8_t* inv_table, uint8_t* solution_tape) {
    for (int i = 0; i < k; i++) solution_tape[i] = inv_table[scramble_tape[k - 1 - i]];
    return k;
}

void apply_homotopy_scramble(float* mat_a_out, float* mat_b_out, const float* canonical_a, const float* canonical_b, const uint8_t* tape, int k, int benchmark_id, int dim, float alpha, int transform_type) {
    if (k == 0) {
        if (canonical_a && mat_a_out) memcpy(mat_a_out, canonical_a, dim * dim * sizeof(float));
        if (canonical_b && mat_b_out) memcpy(mat_b_out, canonical_b, dim * dim * sizeof(float));
        return;
    }
    double gen_d[NUM_OPCODES][MAX_COEFFS];
    float gen_f[NUM_OPCODES][MAX_COEFFS];
    uint8_t inv_table[NUM_OPCODES];
    if (benchmark_id == 0) generate_solvable_isa(gen_f, inv_table, dim, alpha);
    else generate_symplectic_isa(gen_f, inv_table, dim, alpha);
    for (int op = 0; op < NUM_OPCODES; op++) {
        for (int i = 0; i < dim * dim; i++) gen_d[op][i] = (double)gen_f[op][i];
    }
    double a_d[MAX_COEFFS], b_d[MAX_COEFFS], tmp_d[MAX_COEFFS];
    if (canonical_a) for (int i = 0; i < dim * dim; i++) a_d[i] = (double)canonical_a[i];
    else mat_identity_d(a_d, dim);
    if (canonical_b) for (int i = 0; i < dim * dim; i++) b_d[i] = (double)canonical_b[i];
    else mat_identity_d(b_d, dim);

    for (int step = 0; step < k; step++) {
        int op = tape[step];
        int inv_op = inv_table[op];
        if (transform_type == TRANSFORM_LEFT_MULT) {
            matmul_d(tmp_d, gen_d[op], a_d, dim);
            memcpy(a_d, tmp_d, dim * dim * sizeof(double));
        } else {
            matmul_d(tmp_d, gen_d[op], a_d, dim);
            matmul_d(a_d, tmp_d, gen_d[inv_op], dim);
            matmul_d(tmp_d, gen_d[op], b_d, dim);
            matmul_d(b_d, tmp_d, gen_d[inv_op], dim);
        }
    }
    if (mat_a_out) for (int i = 0; i < dim * dim; i++) mat_a_out[i] = (float)a_d[i];
    if (mat_b_out) for (int i = 0; i < dim * dim; i++) mat_b_out[i] = (float)b_d[i];
}

void update_adr_curriculum(float* lambda, int* count, int* successes, bool solved, int window, float thresh, float fail_thresh, float step) {
    (*count)++;
    if (solved) (*successes)++;
    if (*count >= window) {
        float sr = (float)(*successes) / (float)(*count);
        if (sr > thresh) { *lambda += step; if (*lambda > 1.0f) *lambda = 1.0f; }
        else if (sr < fail_thresh) { *lambda -= step; if (*lambda < 0.0f) *lambda = 0.0f; }
        *count = 0; *successes = 0;
    }
}

// ---------------------------------------------------------------------------
// Go-Explore Stepping-Stone Archive
// ---------------------------------------------------------------------------
int go_explore_loss_to_bin(float loss, float initial_loss) {
    if (initial_loss <= 1e-7f) return 0;
    float ratio = loss / initial_loss;
    if (ratio >= 1.0f) return 0;
    if (ratio <= 1e-6f) return NUM_ARCHIVE_BINS - 1;
    float log_val = -10.0f * log10f(ratio);
    int bin = (int)floorf(log_val);
    if (bin < 0) bin = 0;
    if (bin >= NUM_ARCHIVE_BINS) bin = NUM_ARCHIVE_BINS - 1;
    return bin;
}

void go_explore_archive_init(GoExploreArchive* archive, float initial_loss, float reset_prob, bool enabled) {
    if (!archive) return;
    memset(archive->cells, 0, sizeof(archive->cells));
    memset(archive->occupied_indices, 0, sizeof(archive->occupied_indices));
    archive->num_occupied = 0;
    archive->initial_loss = (initial_loss > 0.0f) ? initial_loss : 1.0f;
    archive->min_loss_discovered = archive->initial_loss;
    archive->archive_reset_prob = (reset_prob >= 0.0f && reset_prob <= 1.0f) ? reset_prob : 0.80f;
    archive->enabled = enabled;
    omp_init_lock(&archive->global_lock);
    for (int i = 0; i < NUM_ARCHIVE_BINS; i++) omp_init_lock(&archive->bin_locks[i]);
}

void go_explore_archive_destroy(GoExploreArchive* archive) {
    if (!archive) return;
    for (int i = 0; i < NUM_ARCHIVE_BINS; i++) omp_destroy_lock(&archive->bin_locks[i]);
    omp_destroy_lock(&archive->global_lock);
}

bool go_explore_try_insert(GoExploreArchive* archive, const float* mat_a, const float* mat_b, float loss, const uint8_t* tape, uint16_t tape_len, int dim, uint32_t step) {
    if (!archive || !archive->enabled) return false;
    int bin = go_explore_loss_to_bin(loss, archive->initial_loss);
    if (archive->cells[bin].occupied && loss >= archive->cells[bin].loss) return false;

    omp_set_lock(&archive->bin_locks[bin]);
    ArchiveCell* cell = &archive->cells[bin];
    if (!cell->occupied || loss < cell->loss) {
        memcpy(cell->mat_a, mat_a, dim * dim * sizeof(float));
        if (mat_b) memcpy(cell->mat_b, mat_b, dim * dim * sizeof(float));
        cell->loss = loss;
        cell->tape_len = tape_len;
        if (tape_len > 0) memcpy(cell->tape, tape, tape_len);
        cell->step_discovered = step;
        cell->visit_count = 0;
        if (!cell->occupied) {
            cell->occupied = true;
            omp_set_lock(&archive->global_lock);
            archive->occupied_indices[archive->num_occupied++] = bin;
            if (loss < archive->min_loss_discovered) archive->min_loss_discovered = loss;
            omp_unset_lock(&archive->global_lock);
        }
        omp_unset_lock(&archive->bin_locks[bin]);
        return true;
    }
    omp_unset_lock(&archive->bin_locks[bin]);
    return false;
}

const ArchiveCell* go_explore_sample_stepping_stone(GoExploreArchive* archive, unsigned int* rng) {
    if (!archive || !archive->enabled || archive->num_occupied == 0) return NULL;
    int n = archive->num_occupied;
    *rng = (*rng * 1664525u) + 1013904223u;
    int idx = (int)floorf(powf((float)(*rng >> 8) / 16777216.0f, 0.40f) * (float)n);
    if (idx >= n) idx = n - 1;
    int bin = archive->occupied_indices[n - 1 - idx];
    archive->cells[bin].visit_count++;
    return &archive->cells[bin];
}

bool go_explore_check_local_attractor(GoExploreArchive* archive, const ProblemDescriptor* prob, LocalAttractorReport* report) {
    if (!archive || !archive->enabled || archive->num_occupied == 0 || !prob || !report) return false;

    int best_bin = -1;
    float best_loss = 1e9f;
    float s_star_a[MAX_COEFFS], s_star_b[MAX_COEFFS];
    uint8_t s_star_tape[MAX_TAPE_LEN];
    uint16_t s_star_tape_len = 0;

    omp_set_lock(&archive->global_lock);
    for (int i = 0; i < archive->num_occupied; i++) {
        int b = archive->occupied_indices[i];
        if (archive->cells[b].occupied && archive->cells[b].loss < best_loss) {
            best_loss = archive->cells[b].loss;
            best_bin = b;
        }
    }
    if (best_bin < 0 || best_loss <= 1e-4f) {
        omp_unset_lock(&archive->global_lock);
        return false;
    }

    int dim = prob->active_dim;
    int coeffs = dim * dim;
    memcpy(s_star_a, archive->cells[best_bin].mat_a, coeffs * sizeof(float));
    memcpy(s_star_b, archive->cells[best_bin].mat_b, coeffs * sizeof(float));
    memcpy(s_star_tape, archive->cells[best_bin].tape, archive->cells[best_bin].tape_len);
    s_star_tape_len = archive->cells[best_bin].tape_len;
    omp_unset_lock(&archive->global_lock);

    TransformType tt = (TransformType)prob->transform_type;
    LossMode lm = (LossMode)prob->loss_mode;
    float base_norm = prob->base_norm;
    const float* target_mask = prob->target_mask;
    float min_neighbor_loss = 1e9f;
    float test_a[MAX_COEFFS], test_b[MAX_COEFFS];
    float test_a2[MAX_COEFFS], test_b2[MAX_COEFFS];
    float improvement_threshold = best_loss - 1e-5f;

    for (int a = 0; a < NUM_OPCODES; a++) {
        memcpy(test_a, s_star_a, coeffs * sizeof(float));
        memcpy(test_b, s_star_b, coeffs * sizeof(float));
        apply_group_action(test_a, test_b, prob->generators[a],
                           get_gen_inv_safe(prob, a), dim, tt);
        float l1 = compute_loss(lm, test_a, test_b, target_mask, dim, base_norm);
        if (a != OP_NOOP && l1 < min_neighbor_loss) min_neighbor_loss = l1;
        if (l1 < improvement_threshold) return false;
    }

    for (int a = 0; a < NUM_OPCODES; a++) {
        memcpy(test_a, s_star_a, coeffs * sizeof(float));
        memcpy(test_b, s_star_b, coeffs * sizeof(float));
        apply_group_action(test_a, test_b, prob->generators[a],
                           get_gen_inv_safe(prob, a), dim, tt);
        for (int b = 1; b < NUM_OPCODES; b++) {
            if (prob->inverse_table[a] != NO_INVERSE && b == prob->inverse_table[a]) continue;
            memcpy(test_a2, test_a, coeffs * sizeof(float));
            memcpy(test_b2, test_b, coeffs * sizeof(float));
            apply_group_action(test_a2, test_b2, prob->generators[b],
                               get_gen_inv_safe(prob, b), dim, tt);
            float l2 = compute_loss(lm, test_a2, test_b2, target_mask, dim, base_norm);
            if (l2 < min_neighbor_loss) min_neighbor_loss = l2;
            if (l2 < improvement_threshold) return false;
        }
    }

    report->is_attractor = true;
    report->attractor_loss = best_loss;
    report->min_neighbor_loss = min_neighbor_loss;
    report->num_1hop_checked = 15;
    report->num_2hop_checked = 225;
    memcpy(report->mat_a, s_star_a, coeffs * sizeof(float));
    memcpy(report->mat_b, s_star_b, coeffs * sizeof(float));
    memcpy(report->tape, s_star_tape, s_star_tape_len);
    report->tape_len = s_star_tape_len;
    report->bin_idx = best_bin;
    return true;
}

void go_explore_penalize_cell(GoExploreArchive* archive, int bin_idx, int penalty) {
    if (!archive || bin_idx < 0 || bin_idx >= NUM_ARCHIVE_BINS) return;
    #pragma omp atomic
    archive->cells[bin_idx].visit_count += (uint32_t)penalty;
}

// ---------------------------------------------------------------------------
// Environment Lifecycle (PufferLib Ocean Core)
// ---------------------------------------------------------------------------
void sync_agent_buffers(Noyer* env) {
    if (!env) return;
    if (env->observations && !env->agents[0].observations) env->agents[0].observations = env->observations;
    else if (!env->observations && env->agents[0].observations) env->observations = env->agents[0].observations;
    if (env->actions && !env->agents[0].actions) env->agents[0].actions = env->actions;
    else if (!env->actions && env->agents[0].actions) env->actions = env->agents[0].actions;
    if (env->rewards && !env->agents[0].rewards) env->agents[0].rewards = env->rewards;
    else if (!env->rewards && env->agents[0].rewards) env->rewards = env->agents[0].rewards;
    if (env->terminals && !env->agents[0].terminals) env->agents[0].terminals = env->terminals;
    else if (!env->terminals && env->agents[0].terminals) env->terminals = env->agents[0].terminals;
}

void write_observation(Noyer* env, float current_loss, float loss_delta) {
    if (!env->observations) return;
    int d = env->dim;
    int block_size = NOYER_DIM * NOYER_DIM;

#if defined(__AVX2__)
    if (d == 8) {
        for (int i = 0; i < 8; i++) {
            _mm256_storeu_ps(env->observations + i * 8, _mm256_loadu_ps(env->mat_a + i * 8));
            _mm256_storeu_ps(env->observations + block_size + i * 8, _mm256_loadu_ps(env->mat_b + i * 8));
        }
    } else if (d == 16) {
        for (int i = 0; i < 32; i++) {
            _mm256_storeu_ps(env->observations + i * 8, _mm256_loadu_ps(env->mat_a + i * 8));
            _mm256_storeu_ps(env->observations + block_size + i * 8, _mm256_loadu_ps(env->mat_b + i * 8));
        }
    } else {
        memcpy(env->observations, env->mat_a, d * d * sizeof(float));
        memcpy(env->observations + block_size, env->mat_b, d * d * sizeof(float));
    }
#else
    memcpy(env->observations, env->mat_a, d * d * sizeof(float));
    memcpy(env->observations + block_size, env->mat_b, d * d * sizeof(float));
#endif

    float* telem = env->observations + 3 * block_size;
    telem[TELEM_LAMBDA]          = env->episode_lambda;
    telem[TELEM_DIM_RATIO]       = (float)env->dim / (float)NOYER_DIM;
    telem[TELEM_STEP_RATIO]      = (float)env->tick / (float)env->max_steps;
    telem[TELEM_REMAINING_RATIO] = (float)(env->max_steps - env->tick) / (float)env->max_steps;
    telem[TELEM_TAPE_RATIO]      = (float)env->agent_tape_len / (float)MAX_SCRAMBLE_STEPS;
    telem[TELEM_CURRENT_LOSS]    = current_loss;
    telem[TELEM_LOSS_DELTA]      = loss_delta;
    telem[TELEM_SUCCESS_RATE]    = (env->curriculum_count > 0) ? ((float)env->curriculum_successes / (float)env->curriculum_count) : 0.0f;
    telem[TELEM_LAST_ACTION]     = (float)env->last_action / (float)NUM_OPCODES;
    telem[TELEM_CRITICAL_PHASE]  = (env->episode_lambda >= 0.5f) ? 1.0f : 0.0f;

    float* cand_deltas = env->observations + 3 * block_size + NUM_TELEMETRY;
    if (env->problem) {
        float cand_a[MAX_COEFFS], cand_b[MAX_COEFFS];
        for (int k = 0; k < NUM_OPCODES; k++) {
            memcpy(cand_a, env->mat_a, d * d * sizeof(float));
            memcpy(cand_b, env->mat_b, d * d * sizeof(float));
            apply_group_action(cand_a, cand_b, env->problem->generators[k],
                               get_gen_inv_safe(env->problem, k),
                               d, env->transform_type);
            float cand_l = compute_total_loss(env->loss_mode, cand_a, cand_b,
                                              env->problem->target_mask, d, env->base_norm,
                                              env->geo_weight, env->transform_type);
            cand_deltas[k] = compute_log_candidate_delta(current_loss, cand_l);
        }
    } else {
        memset(cand_deltas, 0, NUM_OPCODES * sizeof(float));
    }
}

void write_observation_full(Noyer* env, float current_loss, float loss_delta) {
    if (!env->observations) return;
    memset(env->observations, 0, OBS_SIZE * sizeof(float));
    int d = env->dim;
    int block_size = NOYER_DIM * NOYER_DIM;
    if (env->problem) {
        memcpy(env->observations + 2 * block_size, env->problem->target_mask, d * d * sizeof(float));
    }
    write_observation(env, current_loss, loss_delta);
}

void reset_instance_env(Noyer* env) {
    env->tick = 0;
    env->episode_return = 0.0f;
    env->last_action = OP_NOOP;
    env->is_replay = false;
    env->episode_lambda = 0.0f;
    env->scramble_len = 0;
    int d = env->dim;
    const ArchiveCell* stone = NULL;

    env->is_scaffolding = false;
    if (env->scaffolding_ratio > 0.0f) {
        env->rng = (env->rng * 1664525u) + 1013904223u;
        float r_scaff = (float)(env->rng >> 8) / 16777216.0f;
        if (r_scaff < env->scaffolding_ratio) env->is_scaffolding = true;
    }

    if (env->is_scaffolding) {
        if (env->problem && env->transform_type == TRANSFORM_CONJUGACY_PAIR) {
            memcpy(env->mat_a, env->problem->state_a, d * d * sizeof(float));
            memcpy(env->mat_b, env->problem->state_b, d * d * sizeof(float));
        } else {
            mat_identity_f(env->mat_a, d);
            mat_identity_f(env->mat_b, d);
        }
        env->rng = (env->rng * 1664525u) + 1013904223u;
        int m = 2 + (int)((env->rng >> 16) % 5);
        for (int step = 0; step < m; step++) {
            env->rng = (env->rng * 1664525u) + 1013904223u;
            int act = 1 + (int)((env->rng >> 16) % (NUM_OPCODES - 1));
            apply_group_action(env->mat_a, env->mat_b, env->problem->generators[act],
                               get_gen_inv_safe(env->problem, act),
                               d, env->transform_type);
        }
        env->agent_tape_len = 0;
        env->prev_loss = compute_total_loss(env->loss_mode, env->mat_a, env->mat_b,
                                            env->problem->target_mask, d, env->base_norm,
                                            env->geo_weight, env->transform_type);
    } else {
        if (env->archive && env->archive->enabled && env->archive->num_occupied > 0) {
            env->rng = (env->rng * 1664525u) + 1013904223u;
            float r = (float)(env->rng >> 8) / 16777216.0f;
            if (r < env->archive->archive_reset_prob) {
                stone = go_explore_sample_stepping_stone(env->archive, &env->rng);
            }
        }
        if (stone != NULL) {
            memcpy(env->mat_a, stone->mat_a, d * d * sizeof(float));
            memcpy(env->mat_b, stone->mat_b, d * d * sizeof(float));
            env->agent_tape_len = (int)stone->tape_len;
            if (stone->tape_len > 0) memcpy(env->agent_tape, stone->tape, stone->tape_len);
            env->prev_loss = stone->loss;
        } else {
            memcpy(env->mat_a, env->problem->state_a, d * d * sizeof(float));
            memcpy(env->mat_b, env->problem->state_b, d * d * sizeof(float));
            env->agent_tape_len = 0;
            env->prev_loss = compute_total_loss(env->loss_mode, env->mat_a, env->mat_b,
                                                env->problem->target_mask, d, env->base_norm,
                                                env->geo_weight, env->transform_type);
        }
    }
    if (env->problem) {
        if (env->singular_mask == 0) {
            for (int k = 0; k < env->problem->num_opcodes; k++) {
                if (matrix_rank_approx(env->problem->generators[k], d, 1e-4f) < d) {
                    env->singular_mask |= (1 << k);
                }
            }
        }
        if (env->problem->algebra_type == ALGEBRA_MONOID) {
            env->current_rank = (uint8_t)matrix_rank_approx(env->mat_a, d, 1e-4f);
        } else {
            env->current_rank = (uint8_t)d;
        }
    }
    sync_agent_buffers(env);
    write_observation_full(env, env->prev_loss, 0.0f);
}

void c_reset(Noyer* env) {
    if (env->problem && env->problem->is_instance) {
        reset_instance_env(env);
        return;
    }
    env->tick = 0;
    env->episode_return = 0.0f;
    env->agent_tape_len = 0;
    env->last_action = OP_NOOP;
    env->is_scaffolding = false;

    float scramble_lambda = env->lambda;
    env->is_replay = false;
    if (env->replay_prob > 0.0f) {
        env->rng = (env->rng * 1664525u) + 1013904223u;
        float r = (float)(env->rng >> 8) / 16777216.0f;
        if (r < env->replay_prob) {
            env->rng = (env->rng * 1664525u) + 1013904223u;
            float r_sub = (float)(env->rng >> 8) / 16777216.0f;
            scramble_lambda = env->replay_min_lambda + r_sub * (env->replay_max_lambda - env->replay_min_lambda);
            env->is_replay = true;
        }
    }
    env->episode_lambda = scramble_lambda;
    env->scramble_len = generate_scramble_tape(env->scramble_tape, scramble_lambda,
                                               MAX_SCRAMBLE_STEPS, env->problem->inverse_table,
                                               NUM_OPCODES, &env->rng);
    if (env->benchmark_id == 0) {
        bool has_non_borel = false;
        for (int i = 0; i < env->scramble_len; i++) {
            uint8_t op = env->scramble_tape[i];
            if (op == 2 || op == 4 || (op >= 5 && op <= 10)) { has_non_borel = true; break; }
        }
        if (!has_non_borel && env->scramble_len > 0) env->scramble_tape[0] = 2;
    }
    apply_homotopy_scramble(env->mat_a, env->mat_b, env->problem->state_a, env->problem->state_b,
                           env->scramble_tape, env->scramble_len, env->benchmark_id, env->dim,
                           TORUS_ALPHA, env->transform_type);
    env->prev_loss = compute_total_loss(env->loss_mode, env->mat_a, env->mat_b,
                                        env->problem->target_mask, env->dim, env->base_norm,
                                        env->geo_weight, env->transform_type);
    if (env->problem) {
        if (env->singular_mask == 0) {
            for (int k = 0; k < env->problem->num_opcodes; k++) {
                if (matrix_rank_approx(env->problem->generators[k], env->dim, 1e-4f) < env->dim) {
                    env->singular_mask |= (1 << k);
                }
            }
        }
        if (env->problem->algebra_type == ALGEBRA_MONOID) {
            env->current_rank = (uint8_t)matrix_rank_approx(env->mat_a, env->dim, 1e-4f);
        } else {
            env->current_rank = (uint8_t)env->dim;
        }
    }
    sync_agent_buffers(env);
    write_observation_full(env, env->prev_loss, 0.0f);
}

void c_step(Noyer* env) {
    env->tick++;
    int action = (int)env->actions[0];
    if (action < 0 || action >= NUM_OPCODES) action = OP_NOOP;
    env->last_action = action;

    const float* gen_inv = get_gen_inv_safe(env->problem, action);
    apply_group_action(env->mat_a, env->mat_b, env->problem->generators[action],
                       gen_inv, env->dim, env->transform_type);

    uint16_t idemp_mask = env->problem ? env->problem->idempotent_mask : 0;
    const uint8_t* inv_tbl = env->problem ? env->problem->inverse_table : NULL;
    peephole_push_ex(env->agent_tape, &env->agent_tape_len, sizeof(env->agent_tape),
                     (uint8_t)action, inv_tbl, idemp_mask);

    // High-performance selective rank check:
    // Only recompute rank if action is singular AND problem is ALGEBRA_MONOID
    bool rank_collapsed = false;
    if (env->problem && env->problem->algebra_type == ALGEBRA_MONOID) {
        if ((env->singular_mask & (1 << action)) != 0) {
            env->current_rank = (uint8_t)matrix_rank_approx(env->mat_a, env->dim, 1e-4f);
        }
        if (env->problem->target_rank > 0 && env->current_rank < env->problem->target_rank) {
            rank_collapsed = true;
        }
    }

    float defect_loss = compute_loss(env->loss_mode, env->mat_a, env->mat_b,
                                     env->problem->target_mask, env->dim, env->base_norm);
    float current_loss = compute_total_loss(env->loss_mode, env->mat_a, env->mat_b,
                                            env->problem->target_mask, env->dim, env->base_norm,
                                            env->geo_weight, env->transform_type);

    bool diverged = !(defect_loss >= 0.0f && defect_loss <= 100.0f) || !(current_loss >= 0.0f && current_loss <= 1000.0f);
    bool board_jam = (!diverged) && is_manifold_dilated(env->mat_a, env->dim, env->base_norm);
    bool solved = (!diverged) && (!board_jam) && (!rank_collapsed) && (defect_loss < env->solve_threshold);

    // Lookahead bypass for instance mode
    if (!diverged && !board_jam && !rank_collapsed && !solved && !env->is_scaffolding && env->problem && env->problem->is_instance) {
        float cand_a[MAX_COEFFS], cand_b[MAX_COEFFS];
        int d = env->dim;
        for (int k = 0; k < NUM_OPCODES; k++) {
            memcpy(cand_a, env->mat_a, d * d * sizeof(float));
            memcpy(cand_b, env->mat_b, d * d * sizeof(float));
            apply_group_action(cand_a, cand_b, env->problem->generators[k],
                               get_gen_inv_safe(env->problem, k),
                               d, env->transform_type);
            float cand_defect = compute_loss(env->loss_mode, cand_a, cand_b,
                                             env->problem->target_mask, d, env->base_norm);
            if (cand_defect < env->solve_threshold) {
                peephole_push_ex(env->agent_tape, &env->agent_tape_len, sizeof(env->agent_tape),
                                 (uint8_t)k, inv_tbl, idemp_mask);
                solved = true;
                break;
            }
        }
    }

    bool tape_overflow = (env->agent_tape_len >= MAX_TAPE_LEN);
    bool truncated = (!diverged) && (!board_jam) && (!rank_collapsed) && (!solved) && (env->tick >= env->max_steps || tape_overflow);
    bool terminated = (diverged || board_jam || rank_collapsed || solved || truncated);

    if (!diverged && !board_jam && !rank_collapsed && !env->is_scaffolding && env->archive && env->archive->enabled && env->problem && env->problem->is_instance) {
        go_explore_try_insert(env->archive, env->mat_a, env->mat_b, defect_loss,
                              env->agent_tape, (uint16_t)env->agent_tape_len,
                              env->dim, (uint32_t)env->tick);
    }

    float loss_delta = diverged ? 0.0f : (env->prev_loss - current_loss);
    float step_rew = 0.0f;
    if (diverged) {
        step_rew = -10.0f;
        env->terminals[0] = 1.0f;
    } else if (board_jam) {
        step_rew = BOARD_JAM_PENALTY;
        env->terminals[0] = 1.0f;
    } else if (rank_collapsed) {
        // Option A: Absorbing Black Hole Trap penalty and termination
        float deficit = (float)(env->problem->target_rank - env->current_rank);
        step_rew = -5.0f - deficit;
        env->terminals[0] = 1.0f;
    } else {
        step_rew = compute_log_ratio_reward(env->prev_loss, current_loss, env->step_penalty);
        if (solved) { step_rew += 100.0f; env->terminals[0] = 1.0f; }
        else if (truncated) {
            float capped = (current_loss > env->trunc_loss_cap) ? env->trunc_loss_cap : current_loss;
            step_rew -= (env->trunc_distance_penalty * capped + env->trunc_failure_cost);
            env->terminals[0] = 1.0f;
        } else {
            env->terminals[0] = 0.0f;
        }
    }
    env->rewards[0] = step_rew;
    env->episode_return += step_rew;

    if (terminated) {
        if (!env->is_scaffolding) {
            env->log.score += (solved ? 1.0f : 0.0f);
            env->log.episode_return += env->episode_return;
            env->log.episode_length += (float)env->tick;
            env->log.perf += (solved ? 1.0f : 0.0f) * (1.0f - (float)env->tick / (float)env->max_steps);
            env->log.lambda_param += env->episode_lambda;
            env->log.obstruction_norm += diverged ? 100.0f : current_loss;
            env->log.success_rate += (solved ? 1.0f : 0.0f);
            if (env->episode_lambda >= 0.5f && !solved) env->log.critical_phase_hit += 1.0f;
            env->log.steps_saved += (float)(env->max_steps - env->tick);
            env->log.n += 1.0f;
        }
        if (!env->is_replay && !env->is_scaffolding) {
            update_adr_curriculum(&env->lambda, &env->curriculum_count, &env->curriculum_successes,
                                 solved, env->curriculum_window, env->curriculum_thresh,
                                 env->curriculum_fail, env->homotopy_step);
        }
        if (solved && !env->is_scaffolding) {
            env->was_solved = true;
            env->last_winning_tape_len = env->agent_tape_len;
            if (env->agent_tape_len > 0) memcpy(env->last_winning_tape, env->agent_tape, env->agent_tape_len);
        } else {
            env->was_solved = false;
        }
        c_reset(env);
    } else {
        env->was_solved = false;
        env->prev_loss = current_loss;
        write_observation(env, env->prev_loss, loss_delta);
    }
}

#if defined(PUFFERLIB_BUILD_MAIN) && defined(PLATFORM_DESKTOP)
#include "noyer_render.h"
void c_render(Noyer* env) {
    if (!env) return;
    if (!env->client && env->problem) {
        GuiProblem* prob = gui_problem_create(env->problem->dim, env->problem->num_opcodes);
        if (prob) {
            snprintf(prob->name, sizeof(prob->name), "Noyer_Bench%d", env->problem->benchmark_id);
            prob->loss_mode = env->problem->loss_mode;
            prob->algebra_type = env->problem->algebra_type;
            prob->target_rank = env->problem->target_rank > 0 ? env->problem->target_rank : env->problem->dim;
            prob->max_steps = env->problem->max_steps;
            prob->base_norm = env->base_norm;
            int n2 = env->problem->dim * env->problem->dim;
            memcpy(prob->mat_a, env->problem->mat_a, n2 * sizeof(float));
            memcpy(prob->mat_b, env->problem->mat_b, n2 * sizeof(float));
            memcpy(prob->generators, env->problem->generators, env->problem->num_opcodes * n2 * sizeof(float));
            for (int k = 0; k < env->problem->num_opcodes; k++) {
                prob->is_singular[k] = (env->singular_mask & (1 << k)) ? 1 : 0;
                if (k == 0) {
                    snprintf(prob->generator_names[k], sizeof(prob->generator_names[k]), "NOOP");
                } else {
                    snprintf(prob->generator_names[k], sizeof(prob->generator_names[k]), "G%d", k);
                }
            }
            env->client = noyer_render_create(prob, 1280, 960);
        }
    }
    if (env->client) {
        int n2 = env->dim * env->dim;
        memcpy(env->client->current_s, env->mat_a, n2 * sizeof(float));
        env->client->current_step = env->tick;
        env->client->last_action = env->last_action;
        noyer_render_frame(env->client);
    }
}
void c_close(Noyer* env) {
    if (env && env->client) {
        GuiProblem* prob = env->client->problem;
        noyer_render_close(env->client);
        if (prob) gui_problem_free(prob);
        env->client = NULL;
    }
}
#else
void c_render(Noyer* env) { (void)env; }
void c_close(Noyer* env) { if (env && env->client) { free(env->client); env->client = NULL; } }
#endif

void init_noyer_env(Noyer* env, int benchmark, int dim, int max_steps, float lambda_init, float step_penalty, float shaping_weight) {
    env->benchmark_id = benchmark;
    env->dim = (dim > 0 && dim <= NOYER_DIM && dim % 2 == 0) ? dim : NOYER_DIM;
    env->max_steps = (max_steps > 0) ? max_steps : 64;
    env->num_agents = 1;
    env->lambda = lambda_init;
    env->homotopy_step = 0.05f;
    env->curriculum_thresh = 0.85f;
    env->curriculum_fail = 0.30f;
    env->curriculum_window = 128;
    env->curriculum_count = 0;
    env->curriculum_successes = 0;
    env->replay_prob = 0.20f;
    env->replay_min_lambda = 0.10f;
    env->replay_max_lambda = 0.40f;
    env->episode_lambda = lambda_init;
    env->is_replay = false;
    env->step_penalty = (step_penalty > 0.0f) ? step_penalty : 0.01f;
    env->shaping_weight = (shaping_weight > 0.0f) ? shaping_weight : DEFAULT_SHAPING_WEIGHT;
    env->solve_threshold = DEFAULT_SOLVE_THRESHOLD;
    env->trunc_distance_penalty = DEFAULT_TRUNC_DISTANCE_PENALTY;
    env->trunc_failure_cost = DEFAULT_TRUNC_FAILURE_COST;
    env->trunc_loss_cap = DEFAULT_TRUNC_LOSS_CAP;
    env->geo_weight = DEFAULT_GEO_WEIGHT;
    env->scaffolding_ratio = 0.0f;
    env->is_scaffolding = false;
    env->current_rank = (uint8_t)env->dim;
    env->singular_mask = 0;
    env->client = NULL;
    env->archive = NULL;
    memset(&env->log, 0, sizeof(Log));

    if (!GLOBAL_PROBLEM_LOADED) init_global_problem_default(benchmark, dim, max_steps);
    env->problem = &GLOBAL_PROBLEM;
    env->benchmark_id = env->problem->benchmark_id;
    env->dim = env->problem->active_dim;
    env->transform_type = (TransformType)env->problem->transform_type;
    env->loss_mode = (LossMode)env->problem->loss_mode;
    int def_max = (max_steps > 0) ? max_steps : 64;
    env->max_steps = (env->problem->max_steps > 0) ? env->problem->max_steps : def_max;
    env->base_norm = env->problem->base_norm;
    sync_agent_buffers(env);
}

// ---------------------------------------------------------------------------
// Vectorized Multi-Environment Engine (OpenMP Parallel)
// ---------------------------------------------------------------------------
struct NoyerVec {
    int num_envs;
    int num_threads;
    int dim;
    int obs_size;
    Noyer* envs;
    float* obs_buf;
    float* act_buf;
    float* rew_buf;
    float* term_buf;
    uint8_t* win_buf;
    uint8_t* win_tapes;
    int* win_tape_lens;
    float min_loss;
    float avg_loss;
    GoExploreArchive archive;
};

NoyerVec* noyer_vec_create(int num_envs, const char* bin_path, int num_threads) {
    return noyer_vec_create_ex(num_envs, bin_path, num_threads, false, 0.0f);
}

NoyerVec* noyer_vec_create_ex(int num_envs, const char* bin_path, int num_threads, bool enable_archive, float archive_reset_prob) {
    if (num_envs <= 0) num_envs = 1024;
    if (num_threads > 0) omp_set_num_threads(num_threads);
    else num_threads = omp_get_max_threads();

    if (bin_path && strlen(bin_path) > 0) {
        if (!load_problem_descriptor(bin_path)) {
            fprintf(stderr, "[NoyerVec] Error loading problem descriptor: %s\n", bin_path);
            return NULL;
        }
    }
    int dim = GLOBAL_PROBLEM_LOADED ? GLOBAL_PROBLEM.active_dim : 8;
    if (dim > 16) {
        fprintf(stderr, "[NoyerVec] C backend cancelled: dimension %d > 16 requires CUDA backend.\n", dim);
        return NULL;
    }

    NoyerVec* vec = (NoyerVec*)calloc(1, sizeof(NoyerVec));
    if (!vec) return NULL;
    vec->num_envs = num_envs;
    vec->num_threads = num_threads;
    vec->dim = dim;
    vec->obs_size = OBS_SIZE;
    vec->min_loss = 1.0f;
    vec->avg_loss = 1.0f;

    vec->envs = (Noyer*)calloc(num_envs, sizeof(Noyer));
    vec->obs_buf = (float*)aligned_alloc(32, (size_t)num_envs * OBS_SIZE * sizeof(float));
    vec->act_buf = (float*)calloc(num_envs, sizeof(float));
    vec->rew_buf = (float*)calloc(num_envs, sizeof(float));
    vec->term_buf = (float*)calloc(num_envs, sizeof(float));
    vec->win_buf = (uint8_t*)calloc(num_envs, sizeof(uint8_t));
    vec->win_tapes = (uint8_t*)calloc((size_t)num_envs * MAX_TAPE_LEN, sizeof(uint8_t));
    vec->win_tape_lens = (int*)calloc(num_envs, sizeof(int));
    memset(vec->obs_buf, 0, (size_t)num_envs * OBS_SIZE * sizeof(float));

    int bench = GLOBAL_PROBLEM_LOADED ? (int)GLOBAL_PROBLEM.benchmark_id : 0;
    int max_s = GLOBAL_PROBLEM_LOADED ? (int)GLOBAL_PROBLEM.max_steps : 64;
    float init_l = 1.0f;
    if (GLOBAL_PROBLEM_LOADED) {
        init_l = compute_loss((LossMode)GLOBAL_PROBLEM.loss_mode, GLOBAL_PROBLEM.state_a,
                              GLOBAL_PROBLEM.state_b, GLOBAL_PROBLEM.target_mask,
                              GLOBAL_PROBLEM.active_dim, GLOBAL_PROBLEM.base_norm);
    }
    go_explore_archive_init(&vec->archive, init_l, archive_reset_prob, enable_archive);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < num_envs; i++) {
        Noyer* env = &vec->envs[i];
        env->observations = vec->obs_buf + i * OBS_SIZE;
        env->actions = vec->act_buf + i;
        env->rewards = vec->rew_buf + i;
        env->terminals = vec->term_buf + i;
        env->rng = (unsigned int)(1337 + i * 7919);
        init_noyer_env(env, bench, dim, max_s, 0.2f, 0.01f, 0.05f);
        env->archive = enable_archive ? &vec->archive : NULL;
        c_reset(env);
    }
    return vec;
}

void noyer_vec_reset(NoyerVec* vec) {
    if (!vec) return;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < vec->num_envs; i++) c_reset(&vec->envs[i]);
}

int noyer_vec_step(NoyerVec* vec) {
    if (!vec) return 0;
    int any_win = 0;
    float sum_l = 0.0f, min_l = 1e9f;

    #pragma omp parallel for reduction(+:any_win, sum_l) reduction(min:min_l) schedule(static)
    for (int i = 0; i < vec->num_envs; i++) {
        Noyer* env = &vec->envs[i];
        c_step(env);
        float l = env->prev_loss;
        sum_l += l;
        if (l < min_l) min_l = l;
        if (env->was_solved) {
            any_win++;
            vec->win_buf[i] = 1;
            vec->win_tape_lens[i] = env->last_winning_tape_len;
            if (env->last_winning_tape_len > 0) {
                memcpy(vec->win_tapes + i * MAX_TAPE_LEN, env->last_winning_tape, env->last_winning_tape_len);
            }
        } else {
            vec->win_buf[i] = 0;
        }
    }
    vec->avg_loss = sum_l / (float)vec->num_envs;
    vec->min_loss = min_l;
    return any_win;
}

void noyer_vec_destroy(NoyerVec* vec) {
    if (!vec) return;
    go_explore_archive_destroy(&vec->archive);
    if (vec->envs) free(vec->envs);
    if (vec->obs_buf) free(vec->obs_buf);
    if (vec->act_buf) free(vec->act_buf);
    if (vec->rew_buf) free(vec->rew_buf);
    if (vec->term_buf) free(vec->term_buf);
    if (vec->win_buf) free(vec->win_buf);
    if (vec->win_tapes) free(vec->win_tapes);
    if (vec->win_tape_lens) free(vec->win_tape_lens);
    free(vec);
}

float* noyer_vec_get_obs(NoyerVec* vec) { return vec ? vec->obs_buf : NULL; }
float* noyer_vec_get_actions(NoyerVec* vec) { return vec ? vec->act_buf : NULL; }
float* noyer_vec_get_rewards(NoyerVec* vec) { return vec ? vec->rew_buf : NULL; }
float* noyer_vec_get_terminals(NoyerVec* vec) { return vec ? vec->term_buf : NULL; }
uint8_t* noyer_vec_get_wins(NoyerVec* vec) { return vec ? vec->win_buf : NULL; }
uint8_t* noyer_vec_get_win_tapes(NoyerVec* vec) { return vec ? vec->win_tapes : NULL; }
int* noyer_vec_get_win_tape_lens(NoyerVec* vec) { return vec ? vec->win_tape_lens : NULL; }
int noyer_vec_get_obs_size(NoyerVec* vec) { return vec ? vec->obs_size : 0; }
int noyer_vec_get_dim(NoyerVec* vec) { return vec ? vec->dim : 0; }
int noyer_vec_get_num_envs(NoyerVec* vec) { return vec ? vec->num_envs : 0; }
float noyer_vec_get_min_loss(NoyerVec* vec) { return vec ? vec->min_loss : 1.0f; }
float noyer_vec_get_avg_loss(NoyerVec* vec) { return vec ? vec->avg_loss : 1.0f; }
int noyer_vec_get_archive_cells(NoyerVec* vec) { return vec ? vec->archive.num_occupied : 0; }
float noyer_vec_get_archive_min_loss(NoyerVec* vec) { return vec ? vec->archive.min_loss_discovered : 1.0f; }
int noyer_vec_get_max_tape_len(NoyerVec* vec) { (void)vec; return MAX_TAPE_LEN; }

int noyer_vec_check_local_attractor(NoyerVec* vec, float* out_mat_a, float* out_mat_b, float* out_loss, float* out_min_neighbor_loss, uint8_t* out_tape, int* out_tape_len, int* out_bin_idx) {
    if (!vec || !vec->archive.enabled || vec->archive.num_occupied == 0) return 0;
    int n = vec->archive.num_occupied;
    int best_bin = vec->archive.occupied_indices[n - 1];
    ArchiveCell* best_cell = &vec->archive.cells[best_bin];
    if (!best_cell->occupied) return 0;

    int d = vec->dim;
    float l0 = best_cell->loss;
    float min_neighbor = 1e9f;
    float cand_a[MAX_COEFFS], cand_b[MAX_COEFFS];
    for (int op = 1; op < NUM_OPCODES; op++) {
        memcpy(cand_a, best_cell->mat_a, d * d * sizeof(float));
        memcpy(cand_b, best_cell->mat_b, d * d * sizeof(float));
        apply_group_action(cand_a, cand_b, GLOBAL_PROBLEM.generators[op],
                           get_gen_inv_safe(&GLOBAL_PROBLEM, op),
                           d, (TransformType)GLOBAL_PROBLEM.transform_type);
        float l = compute_loss((LossMode)GLOBAL_PROBLEM.loss_mode, cand_a, cand_b,
                               GLOBAL_PROBLEM.target_mask, d, GLOBAL_PROBLEM.base_norm);
        if (l < min_neighbor) min_neighbor = l;
    }
    if (min_neighbor >= l0) {
        if (out_mat_a) memcpy(out_mat_a, best_cell->mat_a, d * d * sizeof(float));
        if (out_mat_b) memcpy(out_mat_b, best_cell->mat_b, d * d * sizeof(float));
        if (out_loss) *out_loss = l0;
        if (out_min_neighbor_loss) *out_min_neighbor_loss = min_neighbor;
        if (out_tape && out_tape_len) {
            *out_tape_len = (int)best_cell->tape_len;
            if (best_cell->tape_len > 0) memcpy(out_tape, best_cell->tape, best_cell->tape_len);
        }
        if (out_bin_idx) *out_bin_idx = best_bin;
        return 1;
    }
    return 0;
}

void noyer_vec_penalize_attractor(NoyerVec* vec, int bin_idx, int penalty) {
    if (vec && bin_idx >= 0 && bin_idx < NUM_ARCHIVE_BINS) vec->archive.cells[bin_idx].visit_count += (uint32_t)penalty;
}

void noyer_vec_set_scaffolding_ratio(NoyerVec* vec, float ratio) {
    if (!vec) return;
    for (int i = 0; i < vec->num_envs; i++) vec->envs[i].scaffolding_ratio = ratio;
}

void noyer_vec_set_geo_weight(NoyerVec* vec, float weight) {
    if (!vec) return;
    for (int i = 0; i < vec->num_envs; i++) vec->envs[i].geo_weight = weight;
}

#if defined(PUFFERLIB_BUILD_MAIN)
void puf_init(Env* env, Dict* kwargs) {
    (void)kwargs;
    int benchmark = 1;
    int dim = NOYER_DIM;
    int max_steps = 64;
    float lambda = 0.2f;
    float step_penalty = 0.01f;
    float shaping_weight = 0.05f;
    init_noyer_env(env, benchmark, dim, max_steps, lambda, step_penalty, shaping_weight);
}

void puf_reset(Env* env) {
    c_reset(env);
}

void puf_step(Env* env) {
    c_step(env);
}

void puf_render(Env* env) {
    c_render(env);
}

void puf_close(Env* env) {
    c_close(env);
}

void puf_log(Log* log, Dict* out) {
    if (!log || !out) return;
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "n", log->n);
}
#endif

