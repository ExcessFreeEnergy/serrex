#include "serrex_render.h"
#include <string.h>
#include <ctype.h>

// ---------------------------------------------------------------------------
// Color Palette (Authentic Atari 2600 / Retro Dark Phosphor)
// ---------------------------------------------------------------------------
static const Color PUFF_BG         = (Color){8, 14, 18, 255};
static const Color PUFF_SLATE_DARK = (Color){14, 26, 32, 255};
static const Color PUFF_SLATE_MID  = (Color){24, 46, 56, 255};
static const Color PUFF_GRID_LINE  = (Color){32, 62, 74, 255};
static const Color PUFF_WHITE      = (Color){240, 248, 255, 255};
static const Color PUFF_AMBER      = (Color){255, 176, 0, 255};
static const Color PUFF_CYAN       = (Color){0, 255, 255, 255};
static const Color PUFF_MAGENTA    = (Color){255, 0, 255, 255};
static const Color PUFF_GREEN      = (Color){57, 255, 20, 255};
static const Color PUFF_RED        = (Color){255, 49, 49, 255};
static const Color PUFF_TRACK      = (Color){22, 50, 62, 200};

// Facet Palette for Symmetry Wheel Sprites
static const Color FACET_COLORS[6] = {
    (Color){255, 52, 52, 255},   // 0: Red
    (Color){57, 255, 20, 255},   // 1: Green
    (Color){65, 145, 255, 255},  // 2: Blue
    (Color){255, 220, 0, 255},   // 3: Yellow
    (Color){0, 255, 255, 255},   // 4: Cyan
    (Color){255, 0, 255, 255}    // 5: Magenta
};

// ---------------------------------------------------------------------------
// Mathematical & Dynamic Matrix Helpers
// ---------------------------------------------------------------------------
static inline float wrap_angle(float a) {
    while (a > (float)PI) a -= 2.0f * (float)PI;
    while (a < -(float)PI) a += 2.0f * (float)PI;
    return a;
}

static void matmul_dynamic(float* restrict out, const float* restrict a, const float* restrict b, int dim) {
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            float sum = 0.0f;
            for (int k = 0; k < dim; k++) {
                sum += a[i * dim + k] * b[k * dim + j];
            }
            out[i * dim + j] = sum;
        }
    }
}

int matrix_rank_dynamic(const float* mat, int dim, float tol) {
    float a[MAX_GUI_DIM * MAX_GUI_DIM];
    int n = dim <= MAX_GUI_DIM ? dim : MAX_GUI_DIM;
    memcpy(a, mat, n * n * sizeof(float));

    int rank = 0;
    int lead = 0;
    for (int r = 0; r < n; r++) {
        if (lead >= n) break;
        int i = r;
        while (fabsf(a[i * n + lead]) < tol) {
            i++;
            if (i == n) {
                i = r;
                lead++;
                if (lead == n) return rank;
            }
        }
        if (i != r) {
            for (int k = 0; k < n; k++) {
                float tmp = a[r * n + k];
                a[r * n + k] = a[i * n + k];
                a[i * n + k] = tmp;
            }
        }
        float div = a[r * n + lead];
        if (fabsf(div) > tol) {
            for (int k = 0; k < n; k++) a[r * n + k] /= div;
        }
        for (int j = 0; j < n; j++) {
            if (j != r) {
                float sub = a[j * n + lead];
                for (int k = 0; k < n; k++) {
                    a[j * n + k] -= sub * a[r * n + k];
                }
            }
        }
        lead++;
        rank++;
    }
    return rank;
}

float compute_dynamic_loss(GuiProblem* prob, const float* s) {
    if (!prob || !s) return 0.0f;
    int dim = prob->dim;
    float base_norm = prob->base_norm > 1e-4f ? prob->base_norm : (float)dim;
    float sum_sq = 0.0f;

    switch (prob->loss_mode) {
        case 4: { // LOSS_TARGET_MATRIX
            const float* target = prob->target_mat ? prob->target_mat : prob->mat_b;
            for (int i = 0; i < dim * dim; i++) {
                float diff = s[i] - (target ? target[i] : 0.0f);
                sum_sq += diff * diff;
            }
            return sum_sq / (2.0f * (float)dim * base_norm);
        }
        case 5: { // LOSS_SUBSPACE_CONTAINMENT
            const float* pi = prob->target_mat ? prob->target_mat : prob->mat_b;
            float pi_s[MAX_GUI_DIM * MAX_GUI_DIM];
            if (pi) matmul_dynamic(pi_s, pi, s, dim);
            else memcpy(pi_s, s, dim * dim * sizeof(float));
            for (int i = 0; i < dim * dim; i++) {
                float diff = s[i] - pi_s[i];
                sum_sq += diff * diff;
            }
            return sum_sq / (2.0f * (float)dim * base_norm);
        }
        case 1: { // LOSS_SYMPLECTIC_IDENTITY
            for (int i = 0; i < dim; i++) {
                for (int j = 0; j < dim; j++) {
                    float target = (i == j) ? 1.0f : 0.0f;
                    float diff = s[i * dim + j] - target;
                    sum_sq += diff * diff;
                }
            }
            return sum_sq / (2.0f * (float)dim);
        }
        default: { // Frobenius distance to identity
            for (int i = 0; i < dim; i++) {
                for (int j = 0; j < dim; j++) {
                    float target = (i == j) ? 1.0f : 0.0f;
                    float diff = s[i * dim + j] - target;
                    sum_sq += diff * diff;
                }
            }
            return sum_sq / (2.0f * (float)dim * base_norm);
        }
    }
}

// Computes exp(xi * A) via Taylor series for Lie algebra geodesic
static void matrix_exp_xi(float* out, const float* log_a, int dim, float xi) {
    int n = dim;
    // Start with Identity
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            out[i * n + j] = (i == j) ? 1.0f : 0.0f;
        }
    }
    if (!log_a || fabsf(xi) < 1e-6f) return;

    float term[MAX_GUI_DIM * MAX_GUI_DIM];
    float next_term[MAX_GUI_DIM * MAX_GUI_DIM];
    for (int i = 0; i < n * n; i++) term[i] = (i % (n + 1) == 0) ? 1.0f : 0.0f;

    // Sum 8 Taylor terms: I + (xi*A) + (xi*A)^2/2! + ...
    for (int k = 1; k <= 8; k++) {
        matmul_dynamic(next_term, term, log_a, n);
        float factor = xi / (float)k;
        for (int i = 0; i < n * n; i++) {
            term[i] = next_term[i] * factor;
            out[i] += term[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Procedural Symmetry Wheel Layout Generator
// ---------------------------------------------------------------------------
static void init_procedural_layout(NodeLayout* layout, int dim, float cx, float cy) {
    layout->dim = dim;
    layout->center_x = cx;
    layout->center_y = cy;

    if (dim == 48) {
        // Authenticated Tripartite Rubik Symmetry Wheel: 3 rings of 16 nodes
        layout->num_rings = 3;
        layout->radii[0] = 45.0f;  // Inner
        layout->radii[1] = 80.0f;  // Middle
        layout->radii[2] = 115.0f; // Outer
        layout->nodes_per_ring[0] = 16;
        layout->nodes_per_ring[1] = 16;
        layout->nodes_per_ring[2] = 16;

        for (int r = 0; r < 3; r++) {
            float rad = layout->radii[r];
            for (int k = 0; k < 16; k++) {
                int idx = r * 16 + k;
                float th = ((float)k / 16.0f) * 2.0f * (float)PI - ((float)PI / 2.0f);
                layout->polar_theta[idx] = th;
                layout->polar_radius[idx] = rad;
                layout->ring_idx[idx] = r;
                layout->node_positions[idx] = (Vector2){cx + rad * cosf(th), cy + rad * sinf(th)};
            }
        }
    } else if (dim <= 12) {
        // Single circular ring
        layout->num_rings = 1;
        layout->radii[0] = 90.0f;
        layout->nodes_per_ring[0] = dim;
        for (int k = 0; k < dim; k++) {
            float th = ((float)k / (float)dim) * 2.0f * (float)PI - ((float)PI / 2.0f);
            layout->polar_theta[k] = th;
            layout->polar_radius[k] = layout->radii[0];
            layout->ring_idx[k] = 0;
            layout->node_positions[k] = (Vector2){cx + layout->radii[0] * cosf(th), cy + layout->radii[0] * sinf(th)};
        }
    } else if (dim <= 32) {
        // Dual concentric rings
        layout->num_rings = 2;
        layout->radii[0] = 60.0f;
        layout->radii[1] = 105.0f;
        int d1 = dim / 2;
        int d2 = dim - d1;
        layout->nodes_per_ring[0] = d1;
        layout->nodes_per_ring[1] = d2;

        for (int k = 0; k < d1; k++) {
            float th = ((float)k / (float)d1) * 2.0f * (float)PI - ((float)PI / 2.0f);
            layout->polar_theta[k] = th;
            layout->polar_radius[k] = layout->radii[0];
            layout->ring_idx[k] = 0;
            layout->node_positions[k] = (Vector2){cx + layout->radii[0] * cosf(th), cy + layout->radii[0] * sinf(th)};
        }
        for (int k = 0; k < d2; k++) {
            int idx = d1 + k;
            float th = ((float)k / (float)d2) * 2.0f * (float)PI - ((float)PI / 2.0f);
            layout->polar_theta[idx] = th;
            layout->polar_radius[idx] = layout->radii[1];
            layout->ring_idx[idx] = 1;
            layout->node_positions[idx] = (Vector2){cx + layout->radii[1] * cosf(th), cy + layout->radii[1] * sinf(th)};
        }
    } else {
        // Multi-ring concentric (3 rings up to 64)
        layout->num_rings = 3;
        layout->radii[0] = 45.0f;
        layout->radii[1] = 80.0f;
        layout->radii[2] = 115.0f;
        int per_ring = (dim + 2) / 3;
        int cur = 0;
        for (int r = 0; r < 3 && cur < dim; r++) {
            int count = (cur + per_ring <= dim) ? per_ring : (dim - cur);
            layout->nodes_per_ring[r] = count;
            float rad = layout->radii[r];
            for (int k = 0; k < count; k++) {
                int idx = cur + k;
                float th = ((float)k / (float)count) * 2.0f * (float)PI - ((float)PI / 2.0f);
                layout->polar_theta[idx] = th;
                layout->polar_radius[idx] = rad;
                layout->ring_idx[idx] = r;
                layout->node_positions[idx] = (Vector2){cx + rad * cosf(th), cy + rad * sinf(th)};
            }
            cur += count;
        }
    }
}

// ---------------------------------------------------------------------------
// Dynamic GuiProblem Loaders
// ---------------------------------------------------------------------------
GuiProblem* gui_problem_create(int dim, int num_generators) {
    if (dim < 2 || dim > MAX_GUI_DIM) return NULL;
    if (num_generators < 1 || num_generators > MAX_GUI_GENERATORS) return NULL;

    GuiProblem* prob = (GuiProblem*)calloc(1, sizeof(GuiProblem));
    if (!prob) return NULL;
    prob->dim = dim;
    prob->num_generators = num_generators;
    prob->base_norm = (float)dim;

    prob->mat_a = (float*)calloc(dim * dim, sizeof(float));
    prob->mat_b = (float*)calloc(dim * dim, sizeof(float));
    prob->target_mat = (float*)calloc(dim * dim, sizeof(float));
    prob->generators = (float*)calloc(num_generators * dim * dim, sizeof(float));
    prob->log_generators = (float*)calloc(num_generators * dim * dim, sizeof(float));
    prob->is_singular = (uint8_t*)calloc(num_generators, sizeof(uint8_t));

    // Default target: identity matrix
    for (int i = 0; i < dim; i++) {
        prob->target_mat[i * dim + i] = 1.0f;
    }
    return prob;
}

void gui_problem_free(GuiProblem* prob) {
    if (!prob) return;
    free(prob->mat_a);
    free(prob->mat_b);
    free(prob->target_mat);
    free(prob->generators);
    free(prob->log_generators);
    free(prob->is_singular);
    free(prob);
}

GuiProblem* gui_problem_load_gui_bin(const char* filepath) {
    FILE* f = fopen(filepath, "rb");
    if (!f) return NULL;

    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);

    // Check for standard 18,496-byte ProblemDescriptor ABI
    if (fsize == 18496) {
        uint8_t buf[18496];
        if (fread(buf, 1, 18496, f) != 18496) {
            fclose(f);
            return NULL;
        }
        fclose(f);

        uint8_t dim = buf[4];
        uint8_t loss_mode = buf[6];
        uint8_t max_steps = buf[7];
        uint8_t num_opcodes = buf[8];
        uint8_t alg_type = buf[11];
        uint8_t target_rank = buf[12];
        float base_norm = *(float*)&buf[32];

        if (dim < 2 || dim > 16 || num_opcodes < 1 || num_opcodes > 15) return NULL;

        GuiProblem* prob = gui_problem_create((int)dim, (int)num_opcodes);
        if (!prob) return NULL;

        snprintf(prob->name, sizeof(prob->name), "Problem_%d", *(uint32_t*)buf);
        prob->loss_mode = (int)loss_mode;
        prob->algebra_type = (int)alg_type;
        prob->target_rank = target_rank > 0 ? (int)target_rank : (int)dim;
        prob->max_steps = max_steps > 0 ? (int)max_steps : 64;
        prob->base_norm = base_norm > 1e-4f ? base_norm : (float)dim;

        // mat_a is at offset 64, mat_b at 1088, target_mask at 2112, generators at 3136
        const float* f_mat_a = (const float*)&buf[64];
        const float* f_mat_b = (const float*)&buf[1088];
        const float* f_target = (const float*)&buf[2112];
        const float* f_gens = (const float*)&buf[3136];

        for (int i = 0; i < dim; i++) {
            for (int j = 0; j < dim; j++) {
                prob->mat_a[i * dim + j] = f_mat_a[i * 16 + j];
                prob->mat_b[i * dim + j] = f_mat_b[i * 16 + j];
                prob->target_mat[i * dim + j] = f_target[i * 16 + j];
            }
        }

        for (int k = 0; k < num_opcodes; k++) {
            if (k == 0) {
                snprintf(prob->generator_names[k], sizeof(prob->generator_names[k]), "NOOP");
            } else {
                snprintf(prob->generator_names[k], sizeof(prob->generator_names[k]), "G%d", k);
            }
            float* gen_dst = &prob->generators[k * dim * dim];
            float* log_dst = &prob->log_generators[k * dim * dim];
            const float* gen_src = &f_gens[k * 256];

            for (int i = 0; i < dim; i++) {
                for (int j = 0; j < dim; j++) {
                    gen_dst[i * dim + j] = gen_src[i * 16 + j];
                }
            }

            int r = matrix_rank_dynamic(gen_dst, dim, 1e-3f);
            prob->is_singular[k] = (r < dim) ? 1 : 0;

            // Skew-symmetric Lie logarithm approximation (G - G^T)/2
            for (int i = 0; i < dim; i++) {
                for (int j = 0; j < dim; j++) {
                    log_dst[i * dim + j] = 0.5f * (gen_dst[i * dim + j] - gen_dst[j * dim + i]);
                }
            }
        }
        return prob;
    }

    // Dynamic GUI Binary format
    uint32_t magic = 0, version = 0;
    if (fread(&magic, sizeof(uint32_t), 1, f) != 1 || magic != SERREX_GUI_MAGIC) {
        fclose(f);
        return NULL;
    }
    if (fread(&version, sizeof(uint32_t), 1, f) != 1) {
        fclose(f);
        return NULL;
    }

    char name[64] = {0};
    uint32_t dim = 0, num_gen = 0, loss_mode = 0, alg_type = 0, target_rank = 0, max_steps = 0;
    float base_norm = 1.0f;

    if (fread(name, 64, 1, f) != 1 ||
        fread(&dim, sizeof(uint32_t), 1, f) != 1 ||
        fread(&num_gen, sizeof(uint32_t), 1, f) != 1 ||
        fread(&loss_mode, sizeof(uint32_t), 1, f) != 1 ||
        fread(&alg_type, sizeof(uint32_t), 1, f) != 1 ||
        fread(&target_rank, sizeof(uint32_t), 1, f) != 1 ||
        fread(&max_steps, sizeof(uint32_t), 1, f) != 1 ||
        fread(&base_norm, sizeof(float), 1, f) != 1) {
        fclose(f);
        return NULL;
    }

    GuiProblem* prob = gui_problem_create((int)dim, (int)num_gen);
    if (!prob) { fclose(f); return NULL; }

    snprintf(prob->name, sizeof(prob->name), "%s", name);
    prob->loss_mode = (int)loss_mode;
    prob->algebra_type = (int)alg_type;
    prob->target_rank = (int)target_rank;
    prob->max_steps = (int)max_steps;
    prob->base_norm = base_norm;

    if (fread(prob->is_singular, sizeof(uint8_t), num_gen, f) != num_gen) {
        gui_problem_free(prob); fclose(f); return NULL;
    }
    for (uint32_t k = 0; k < num_gen; k++) {
        if (fread(prob->generator_names[k], 32, 1, f) != 1) {
            gui_problem_free(prob); fclose(f); return NULL;
        }
    }
    if (fread(prob->mat_a, sizeof(float), dim * dim, f) != dim * dim ||
        fread(prob->mat_b, sizeof(float), dim * dim, f) != dim * dim ||
        fread(prob->target_mat, sizeof(float), dim * dim, f) != dim * dim ||
        fread(prob->generators, sizeof(float), num_gen * dim * dim, f) != num_gen * dim * dim ||
        fread(prob->log_generators, sizeof(float), num_gen * dim * dim, f) != num_gen * dim * dim) {
        gui_problem_free(prob); fclose(f); return NULL;
    }

    fclose(f);
    return prob;
}

// ---------------------------------------------------------------------------
// Client Lifecycle
// ---------------------------------------------------------------------------
Client* serrex_render_create(GuiProblem* prob, int win_w, int win_h) {
    if (!prob) return NULL;

    Client* client = (Client*)calloc(1, sizeof(Client));
    if (!client) return NULL;

    client->problem = prob;
    client->canvas_width = 640;
    client->canvas_height = 480;
    client->window_width = win_w > 0 ? win_w : 1280;
    client->window_height = win_h > 0 ? win_h : 960;

    SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_VSYNC_HINT);
    char title[128];
    snprintf(title, sizeof(title), "SERREX-2600 Arcade [%s | d=%d]", prob->name, prob->dim);
    InitWindow(client->window_width, client->window_height, title);
    SetTargetFPS(60);

    client->canvas = LoadRenderTexture(client->canvas_width, client->canvas_height);
    SetTextureFilter(client->canvas.texture, TEXTURE_FILTER_POINT);

    init_procedural_layout(&client->layout, prob->dim, 160.0f, 230.0f);

    int n2 = prob->dim * prob->dim;
    client->current_s = (float*)calloc(n2, sizeof(float));
    client->prev_s = (float*)calloc(n2, sizeof(float));
    client->render_s = (float*)calloc(n2, sizeof(float));

    memcpy(client->current_s, prob->mat_a, n2 * sizeof(float));
    memcpy(client->prev_s, prob->mat_a, n2 * sizeof(float));
    memcpy(client->render_s, prob->mat_a, n2 * sizeof(float));

    client->current_step = 0;
    client->last_action = 0;
    client->current_rank = matrix_rank_dynamic(client->current_s, prob->dim, 1e-3f);
    client->current_loss = compute_dynamic_loss(prob, client->current_s);
    client->score = 0.0f;
    client->solved = client->current_loss < 1e-4f;
    client->rank_collapse = client->current_rank < prob->target_rank;

    client->anim_speed = 0.12f; // ~8 frames animation
    client->autoplay_interval = 0.35f; // Step every 0.35s in autoplay
    snprintf(client->status_msg, sizeof(client->status_msg), "READY. PRESS 1-%d TO TURN OR 'A' FOR AUTOPLAY.", prob->num_generators);
    client->status_timer = 5.0f;

    return client;
}

void serrex_render_close(Client* client) {
    if (!client) return;
    UnloadRenderTexture(client->canvas);
    CloseWindow();
    free(client->current_s);
    free(client->prev_s);
    free(client->render_s);
    if (client->trajectory) free(client->trajectory);
    free(client);
}

void serrex_render_load_trajectory(Client* client, const uint8_t* tape, int len) {
    if (!client || !tape || len <= 0) return;
    if (client->trajectory) free(client->trajectory);
    client->trajectory = (uint8_t*)malloc(len);
    memcpy(client->trajectory, tape, len);
    client->trajectory_len = len;
    client->trajectory_cursor = 0;
    snprintf(client->status_msg, sizeof(client->status_msg), "LOADED TRAJECTORY (%d STEPS). PRESS SPACE TO ADVANCE.", len);
    client->status_timer = 4.0f;
}

void serrex_render_reset(Client* client) {
    if (!client || !client->problem) return;
    int n2 = client->problem->dim * client->problem->dim;
    memcpy(client->current_s, client->problem->mat_a, n2 * sizeof(float));
    memcpy(client->prev_s, client->problem->mat_a, n2 * sizeof(float));
    memcpy(client->render_s, client->problem->mat_a, n2 * sizeof(float));

    client->current_step = 0;
    client->last_action = 0;
    client->animating = false;
    client->anim_progress = 0.0f;
    client->spark_count = 0;
    client->current_rank = matrix_rank_dynamic(client->current_s, client->problem->dim, 1e-3f);
    client->current_loss = compute_dynamic_loss(client->problem, client->current_s);
    client->solved = client->current_loss < 1e-4f;
    client->rank_collapse = client->current_rank < client->problem->target_rank;
    client->trajectory_cursor = 0;
    snprintf(client->status_msg, sizeof(client->status_msg), "SYSTEM RESET TO GROUND FRAME S0.");
    client->status_timer = 2.0f;
}

// ---------------------------------------------------------------------------
// Step Action & Spawn Cycle Sparks
// ---------------------------------------------------------------------------
void serrex_render_step_action(Client* client, int action) {
    if (!client || !client->problem) return;
    if (action < 1 || action >= client->problem->num_generators) return;
    GuiProblem* prob = client->problem;
    int dim = prob->dim;
    int n2 = dim * dim;

    // Save previous state
    memcpy(client->prev_s, client->current_s, n2 * sizeof(float));

    const float* gen = &prob->generators[action * n2];
    float next_s[MAX_GUI_DIM * MAX_GUI_DIM];
    matmul_dynamic(next_s, gen, client->current_s, dim);
    memcpy(client->current_s, next_s, n2 * sizeof(float));

    client->current_step++;
    client->last_action = action;
    int new_rank = matrix_rank_dynamic(client->current_s, dim, 1e-3f);
    float new_loss = compute_dynamic_loss(prob, client->current_s);

    if (new_loss < client->current_loss) {
        client->score += (client->current_loss - new_loss) * 1000.0f + 50.0f;
    }
    client->current_loss = new_loss;
    client->current_rank = new_rank;
    client->solved = client->current_loss < 1e-4f;
    client->rank_collapse = (client->current_rank < prob->target_rank);

    // Setup Animation
    client->animating = true;
    client->anim_progress = 0.0f;
    client->anim_action = action;

    // Spawn sparks along active permutation cycles or converging projections
    client->spark_count = 0;
    bool is_singular = prob->is_singular && prob->is_singular[action];

    for (int j = 0; j < dim && client->spark_count < MAX_SPARKS - 4; j++) {
        for (int i = 0; i < dim; i++) {
            float weight = fabsf(gen[i * dim + j]);
            if (weight > 0.4f && i != j) {
                Spark* sp = &client->sparks[client->spark_count++];
                sp->start_theta = client->layout.polar_theta[j];
                sp->end_theta = client->layout.polar_theta[i];
                sp->radius = client->layout.polar_radius[j];
                sp->progress = 0.0f;
                sp->speed = 0.10f;
                sp->color = is_singular ? PUFF_AMBER : PUFF_CYAN;
                sp->active = true;
                sp->is_converging = is_singular;
                sp->target_pos = client->layout.node_positions[i];
            }
        }
    }

    const char* gen_lbl = prob->generator_names[action];
    if (!gen_lbl || gen_lbl[0] == '\0') gen_lbl = "G";
    if (client->rank_collapse) {
        snprintf(client->status_msg, sizeof(client->status_msg), "ACTION %s: !! RANK COLLAPSE (RANK %d < %d) !!", gen_lbl, new_rank, prob->target_rank);
    } else if (client->solved) {
        snprintf(client->status_msg, sizeof(client->status_msg), "ACTION %s: GOAL RESTORED! MACHINE PRECISION DEFECT (%.6f).", gen_lbl, new_loss);
    } else {
        snprintf(client->status_msg, sizeof(client->status_msg), "ACTION %s APPLIED. DEFECT = %.4f", gen_lbl, new_loss);
    }
    client->status_timer = 3.0f;
}

// ---------------------------------------------------------------------------
// Render Frame: Top HUD, Symmetry Wheel, Heatmap, Opcode Tray
// ---------------------------------------------------------------------------
void serrex_render_frame(Client* client) {
    if (!client || !client->problem) return;
    GuiProblem* prob = client->problem;
    int dim = prob->dim;
    float dt = GetFrameTime();

    // 1. Process Input
    if (IsKeyPressed(KEY_ESCAPE)) {
        CloseWindow();
        return;
    }
    if (IsKeyPressed(KEY_TAB)) {
        ToggleFullscreen();
    }
    if (IsKeyPressed(KEY_R)) {
        serrex_render_reset(client);
    }
    if (IsKeyPressed(KEY_A)) {
        client->autoplay = !client->autoplay;
        if (!client->trajectory || client->trajectory_len == 0) {
            snprintf(client->status_msg, sizeof(client->status_msg), "AUTOPLAY: NO TRAJECTORY LOADED. USE 1-9 TO EXPLORE.");
        } else if (client->trajectory_cursor >= client->trajectory_len) {
            client->trajectory_cursor = 0;
            snprintf(client->status_msg, sizeof(client->status_msg), "AUTOPLAY RESTARTED FROM STEP 0 (%d STEPS).", client->trajectory_len);
        } else {
            snprintf(client->status_msg, sizeof(client->status_msg), "AUTOPLAY %s (%d/%d STEPS).",
                     client->autoplay ? "ENGAGED" : "PAUSED", client->trajectory_cursor, client->trajectory_len);
        }
        client->status_timer = 3.0f;
    }
    if (IsKeyPressed(KEY_SPACE)) {
        if (client->trajectory && client->trajectory_cursor < client->trajectory_len) {
            int act = client->trajectory[client->trajectory_cursor++];
            serrex_render_step_action(client, act);
        } else if (client->trajectory && client->trajectory_cursor >= client->trajectory_len) {
            snprintf(client->status_msg, sizeof(client->status_msg), "TRAJECTORY END REACHED. PRESS [R] TO RESET.");
            client->status_timer = 2.0f;
        }
    }

    // Number keys 1-9, 0
    for (int k = 1; k <= 9 && k < prob->num_generators; k++) {
        if (IsKeyPressed(KEY_ONE + (k - 1))) {
            serrex_render_step_action(client, k);
        }
    }
    if (prob->num_generators > 10 && IsKeyPressed(KEY_ZERO)) {
        serrex_render_step_action(client, 10);
    }
    // Letters Q, W, E, T, Y, U for opcodes 11..16 (leaving R for reset)
    const int letter_keys[6] = {KEY_Q, KEY_W, KEY_E, KEY_T, KEY_Y, KEY_U};
    for (int k = 0; k < 6 && (11 + k) < prob->num_generators; k++) {
        if (IsKeyPressed(letter_keys[k])) {
            serrex_render_step_action(client, 11 + k);
        }
    }

    // Autoplay step timer
    if (client->autoplay && !client->animating) {
        client->autoplay_timer += dt;
        if (client->autoplay_timer >= client->autoplay_interval) {
            client->autoplay_timer = 0.0f;
            if (client->trajectory && client->trajectory_cursor < client->trajectory_len) {
                int act = client->trajectory[client->trajectory_cursor++];
                serrex_render_step_action(client, act);
                if (client->trajectory_cursor >= client->trajectory_len) {
                    if (client->solved) {
                        snprintf(client->status_msg, sizeof(client->status_msg),
                                 "VERIFIED! GOAL RESTORED IN %d STEPS (DEFECT %.6f).", client->current_step, client->current_loss);
                    } else {
                        snprintf(client->status_msg, sizeof(client->status_msg),
                                 "AUTOPLAY COMPLETE (%d STEPS). FINAL DEFECT: %.4f.", client->current_step, client->current_loss);
                    }
                    client->status_timer = 5.0f;
                }
            }
        }
    }

    // 2. Update Lie Geodesic & Affine Wedge Animation
    if (client->animating) {
        client->anim_progress += client->anim_speed;
        if (client->anim_progress >= 1.0f) {
            client->anim_progress = 1.0f;
            client->animating = false;
            memcpy(client->render_s, client->current_s, dim * dim * sizeof(float));
        } else {
            float xi = client->anim_progress;
            int act = client->anim_action;
            bool is_sing = prob->is_singular && prob->is_singular[act];

            if (is_sing) {
                // Affine Lie Wedge interpolation: S(xi) = (1 - xi)*S_prev + xi*S_curr
                for (int i = 0; i < dim * dim; i++) {
                    client->render_s[i] = (1.0f - xi) * client->prev_s[i] + xi * client->current_s[i];
                }
            } else {
                // Exact Lie Algebra Geodesic: S(xi) = exp(xi * A_k) * S_prev
                const float* log_a = &prob->log_generators[act * dim * dim];
                float exp_m[MAX_GUI_DIM * MAX_GUI_DIM];
                matrix_exp_xi(exp_m, log_a, dim, xi);
                matmul_dynamic(client->render_s, exp_m, client->prev_s, dim);
            }
        }
    } else {
        memcpy(client->render_s, client->current_s, dim * dim * sizeof(float));
    }

    // Update Sparks
    for (int s = 0; s < client->spark_count; s++) {
        Spark* sp = &client->sparks[s];
        if (sp->active) {
            sp->progress += sp->speed;
            if (sp->progress >= 1.0f) sp->active = false;
        }
    }

    if (client->status_timer > 0.0f) client->status_timer -= dt;

    // 3. Render into Low-Res 640x480 Virtual Canvas
    BeginTextureMode(client->canvas);
    ClearBackground(PUFF_BG);

    // --- TOP HUD: STATUS BAR ---
    DrawRectangle(0, 0, 640, 50, PUFF_SLATE_DARK);
    DrawLine(0, 50, 640, 50, PUFF_GRID_LINE);

    DrawText("SERREX-2600", 12, 16, 20, PUFF_AMBER);
    DrawText(TextFormat("SCORE: %06d", (int)client->score), 150, 18, 16, PUFF_WHITE);

    // DEFECT Boss Bar
    DrawText("DEFECT:", 285, 18, 14, PUFF_WHITE);
    DrawRectangle(345, 17, 100, 16, PUFF_SLATE_MID);
    float norm_defect = fminf(client->current_loss, 2.0f) / 2.0f;
    float fill_w = fmaxf(2.0f, (1.0f - norm_defect) * 96.0f);
    Color defect_color = (client->current_loss < 0.05f) ? PUFF_GREEN : ((client->current_loss < 0.4f) ? PUFF_AMBER : PUFF_RED);
    DrawRectangle(347, 19, (int)fill_w, 12, defect_color);
    DrawRectangleLines(345, 17, 100, 16, PUFF_WHITE);
    DrawText(TextFormat("%.3f", client->current_loss), 450, 18, 14, defect_color);

    // RANK Gauge
    if (client->rank_collapse) {
        bool flash = ((int)(GetTime() * 4.0)) % 2 == 0;
        DrawRectangle(510, 14, 118, 22, flash ? PUFF_RED : PUFF_SLATE_MID);
        DrawText("! COLLAPSE !", 516, 18, 14, PUFF_WHITE);
    } else {
        DrawText(TextFormat("RANK: %02d", client->current_rank), 515, 18, 15, PUFF_CYAN);
    }

    // --- LEFT PANEL: THE SYMMETRY WHEEL (TOPOLOGICAL GRAPH) ---
    DrawRectangle(10, 58, 300, 344, PUFF_SLATE_DARK);
    DrawRectangleLines(10, 58, 300, 344, PUFF_GRID_LINE);
    DrawText("THE SYMMETRY WHEEL", 20, 66, 14, PUFF_AMBER);
    DrawText("Topological State Graph", 20, 82, 10, PUFF_WHITE);

    // Draw circular permutation tracks
    float cx = client->layout.center_x;
    float cy = client->layout.center_y;
    for (int r = 0; r < client->layout.num_rings; r++) {
        DrawCircleLines((int)cx, (int)cy, client->layout.radii[r], PUFF_TRACK);
    }
    // For Rubik 48: draw 6 sector lines
    if (dim == 48) {
        for (int sec = 0; sec < 6; sec++) {
            float ang = ((float)sec / 6.0f) * 2.0f * (float)PI;
            DrawLine((int)cx, (int)cy, (int)(cx + 120.0f * cosf(ang)), (int)(cy + 120.0f * sinf(ang)), PUFF_SLATE_MID);
        }
    }

    // Draw active sparks along tracks
    for (int s = 0; s < client->spark_count; s++) {
        Spark* sp = &client->sparks[s];
        if (sp->active) {
            float delta = wrap_angle(sp->end_theta - sp->start_theta);
            float cur_th = sp->start_theta + sp->progress * delta;
            float px = cx + sp->radius * cosf(cur_th);
            float py = cy + sp->radius * sinf(cur_th);
            DrawCircle((int)px, (int)py, 3.0f, sp->color);
            if (sp->is_converging && sp->progress > 0.8f) {
                DrawCircle((int)sp->target_pos.x, (int)sp->target_pos.y, 6.0f, PUFF_WHITE);
            }
        }
    }

    // Draw Nodes (8x8 pixel circular sprites with facet coloring)
    for (int j = 0; j < dim; j++) {
        // Find dominant component in column j
        int dom_idx = 0;
        float max_val = 0.0f;
        float col_norm = 0.0f;
        for (int i = 0; i < dim; i++) {
            float v = client->render_s[i * dim + j];
            col_norm += v * v;
            if (fabsf(v) > max_val) {
                max_val = fabsf(v);
                dom_idx = i;
            }
        }

        Vector2 pos = client->layout.node_positions[j];
        // If animated, interpolate moving node coordinates along circular arc
        if (client->animating) {
            int act = client->anim_action;
            const float* gen = &prob->generators[(act - 1) * dim * dim];
            for (int i = 0; i < dim; i++) {
                if (fabsf(gen[i * dim + j]) > 0.4f && i != j) {
                    float th_start = client->layout.polar_theta[j];
                    float th_end = client->layout.polar_theta[i];
                    float th_cur = th_start + client->anim_progress * wrap_angle(th_end - th_start);
                    float rad = client->layout.polar_radius[j];
                    pos.x = cx + rad * cosf(th_cur);
                    pos.y = cy + rad * sinf(th_cur);
                    break;
                }
            }
        }

        Color node_color = FACET_COLORS[dom_idx % 6];
        if (col_norm < 0.05f) {
            // Extinguished / Rank Collapsed node
            DrawCircle((int)pos.x, (int)pos.y, 4.0f, PUFF_SLATE_MID);
            DrawCircleLines((int)pos.x, (int)pos.y, 5.0f, PUFF_RED);
        } else {
            DrawCircle((int)pos.x, (int)pos.y, 4.5f, node_color);
            DrawCircleLines((int)pos.x, (int)pos.y, 5.0f, PUFF_WHITE);
        }
    }

    // --- RIGHT PANEL: ALGEBRAIC DENSITY HUD (MATRIX HEATMAP S_ij) ---
    DrawRectangle(320, 58, 310, 344, PUFF_SLATE_DARK);
    DrawRectangleLines(320, 58, 310, 344, PUFF_GRID_LINE);
    DrawText("ALGEBRAIC DENSITY HUD", 330, 66, 14, PUFF_AMBER);
    DrawText("Matrix Heatmap S_ij", 330, 82, 10, PUFF_WHITE);

    int grid_w = 260;
    int cell_sz = grid_w / dim;
    if (cell_sz > 26) cell_sz = 26;
    if (cell_sz < 3) cell_sz = 3;
    int off_x = 345 + (grid_w - dim * cell_sz) / 2;
    int off_y = 100;

    float sum_diag = 0.0f, sum_all = 0.0f;
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            float val = client->render_s[i * dim + j];
            float abs_val = fabsf(val);
            sum_all += abs_val;
            if (i == j) sum_diag += abs_val;

            Color cell_c = PUFF_SLATE_MID;
            if (abs_val > 0.01f) {
                float intensity = fminf(abs_val, 1.2f) / 1.2f;
                if (val > 0.0f) {
                    cell_c = (Color){(unsigned char)(PUFF_CYAN.r * intensity), (unsigned char)(PUFF_CYAN.g * intensity), (unsigned char)(PUFF_CYAN.b * intensity), 255};
                } else {
                    cell_c = (Color){(unsigned char)(PUFF_MAGENTA.r * intensity), (unsigned char)(PUFF_MAGENTA.g * intensity), (unsigned char)(PUFF_MAGENTA.b * intensity), 255};
                }
            }
            int rx = off_x + j * cell_sz;
            int ry = off_y + i * cell_sz;
            DrawRectangle(rx, ry, cell_sz - 1, cell_sz - 1, cell_c);
            if (i == j && cell_sz >= 6) {
                DrawRectangleLines(rx, ry, cell_sz - 1, cell_sz - 1, PUFF_WHITE);
            }
        }
    }

    float diag_dom = sum_all > 1e-4f ? (sum_diag / sum_all) * 100.0f : 0.0f;
    int info_y = off_y + dim * cell_sz + 12;
    DrawText(TextFormat("DIAG DOMINANCE: %4.1f%%", diag_dom), 340, info_y, 12, PUFF_CYAN);
    DrawText(TextFormat("ALGEBRA: %s", prob->algebra_type == 1 ? "MONOID (M_d)" : "GROUP (GL_d)"), 340, info_y + 16, 12, PUFF_AMBER);
    DrawText(TextFormat("TAPE: %02d / %02d", client->current_step, prob->max_steps), 500, info_y, 12, PUFF_WHITE);

    // --- BOTTOM HUD: OPCODE TRAY & FEEDBACK ---
    DrawRectangle(0, 410, 640, 70, PUFF_SLATE_DARK);
    DrawLine(0, 410, 640, 410, PUFF_GRID_LINE);

    int btn_w = 42;
    int btn_h = 24;
    int start_bx = 10;
    int max_btn = prob->num_generators - 1;
    if (max_btn > 14) max_btn = 14;
    for (int k = 1; k <= max_btn; k++) {
        int bx = start_bx + (k - 1) * (btn_w + 3);
        bool is_sing = prob->is_singular && prob->is_singular[k];
        bool is_last = (client->last_action == k);

        Color bcol = is_last ? PUFF_AMBER : PUFF_SLATE_MID;
        DrawRectangle(bx, 418, btn_w, btn_h, bcol);
        DrawRectangleLines(bx, 418, btn_w, btn_h, is_sing ? PUFF_RED : PUFF_CYAN);

        const char* lbl = prob->generator_names[k];
        if (!lbl || lbl[0] == '\0') lbl = TextFormat("G%d", k);
        DrawText(lbl, bx + (btn_w - MeasureText(lbl, 10)) / 2, 424, 10, is_last ? PUFF_BG : PUFF_WHITE);
    }

    // Status Banner & Controls
    DrawText(client->status_msg, 12, 448, 11, client->rank_collapse ? PUFF_RED : (client->solved ? PUFF_GREEN : PUFF_WHITE));
    DrawText("[1-9/Q-Y]: Turn | [SPACE]: Step | [A]: Autoplay | [R]: Reset | [ESC]: Quit", 12, 462, 10, PUFF_AMBER);

    EndTextureMode();

    // 4. Draw Scaled Canvas to Real Window with Aspect Ratio Preservation
    BeginDrawing();
    ClearBackground(BLACK);

    float scale = fminf((float)GetScreenWidth() / (float)client->canvas_width,
                        (float)GetScreenHeight() / (float)client->canvas_height);
    int dest_w = (int)(client->canvas_width * scale);
    int dest_h = (int)(client->canvas_height * scale);
    int dest_x = (GetScreenWidth() - dest_w) / 2;
    int dest_y = (GetScreenHeight() - dest_h) / 2;

    Rectangle src_rec = {0.0f, 0.0f, (float)client->canvas.texture.width, -(float)client->canvas.texture.height};
    Rectangle dest_rec = {(float)dest_x, (float)dest_y, (float)dest_w, (float)dest_h};
    DrawTexturePro(client->canvas.texture, src_rec, dest_rec, (Vector2){0, 0}, 0.0f, WHITE);

    EndDrawing();
}

// ---------------------------------------------------------------------------
// Standalone GUI Entrypoint (serrex_gui)
// ---------------------------------------------------------------------------
#if defined(SERREX_GUI_MAIN)
int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <problem.gui.bin | problem.bin> [--word <tape>] [--cert <cert.json>] [--fps <60>] [--autoplay]\n", argv[0]);
        return 1;
    }

    const char* prob_path = argv[1];
    GuiProblem* prob = gui_problem_load_gui_bin(prob_path);
    if (!prob) {
        fprintf(stderr, "[serrex_gui] Error: Unable to load GUI problem descriptor '%s'\n", prob_path);
        return 1;
    }

    Client* client = serrex_render_create(prob, 1280, 960);
    if (!client) {
        gui_problem_free(prob);
        return 1;
    }

    bool smoke_test = false;
    int max_frames = 0;

    // Parse options
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--word") == 0 && i + 1 < argc) {
            const char* word_str = argv[++i];
            uint8_t tape[256];
            int tape_len = 0;
            char buf[512];
            strncpy(buf, word_str, sizeof(buf) - 1);
            buf[sizeof(buf) - 1] = '\0';
            char* tok = strtok(buf, ", ");
            while (tok && tape_len < 256) {
                while (*tok == ' ') tok++;
                if (*tok == 'G' || *tok == 'g' || *tok == '_') tok++;
                if (isdigit(*tok)) {
                    tape[tape_len++] = (uint8_t)atoi(tok);
                }
                tok = strtok(NULL, ", ");
            }
            if (tape_len > 0) {
                serrex_render_load_trajectory(client, tape, tape_len);
            }
        } else if (strcmp(argv[i], "--cert") == 0 && i + 1 < argc) {
            const char* cert_path = argv[++i];
            FILE* fc = fopen(cert_path, "r");
            if (fc) {
                fseek(fc, 0, SEEK_END);
                long fsz = ftell(fc);
                fseek(fc, 0, SEEK_SET);
                if (fsz > 0 && fsz < 10000000) {
                    char* cbuf = (char*)malloc(fsz + 1);
                    size_t read_bytes = fread(cbuf, 1, fsz, fc);
                    cbuf[read_bytes] = '\0';
                    uint8_t tape[256];
                    int tape_len = 0;

                    // 1. Try "certificate_word": [ ... ]
                    char* p_word = strstr(cbuf, "\"certificate_word\"");
                    if (p_word) {
                        char* bracket = strchr(p_word, '[');
                        if (bracket) {
                            char* end_b = strchr(bracket, ']');
                            if (end_b) {
                                char* cur = bracket + 1;
                                while (cur < end_b && tape_len < 256) {
                                    while (cur < end_b && (*cur == ' ' || *cur == '\n' || *cur == '\r' || *cur == '\t' || *cur == ',')) cur++;
                                    if (cur >= end_b) break;
                                    if (isdigit(*cur)) {
                                        tape[tape_len++] = (uint8_t)atoi(cur);
                                        while (cur < end_b && isdigit(*cur)) cur++;
                                    } else {
                                        cur++;
                                    }
                                }
                            }
                        }
                    }

                    // 2. If certificate_word had no actions, try "action": X
                    if (tape_len == 0) {
                        char* p = cbuf;
                        while ((p = strstr(p, "\"action\"")) != NULL && tape_len < 256) {
                            p += 8;
                            while (*p == ' ' || *p == ':') p++;
                            if (isdigit(*p)) {
                                int act = atoi(p);
                                if (act > 0) tape[tape_len++] = (uint8_t)act;
                                while (isdigit(*p)) p++;
                            }
                        }
                    }

                    free(cbuf);
                    if (tape_len > 0) {
                        serrex_render_load_trajectory(client, tape, tape_len);
                    }
                }
                fclose(fc);
            }
        } else if (strcmp(argv[i], "--autoplay") == 0) {
            client->autoplay = true;
        } else if (strcmp(argv[i], "--smoke-test") == 0 || strcmp(argv[i], "--test") == 0) {
            smoke_test = true;
            max_frames = 5;
        } else if (strcmp(argv[i], "--max-frames") == 0 && i + 1 < argc) {
            max_frames = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--fps") == 0 && i + 1 < argc) {
            int fps = atoi(argv[++i]);
            if (fps > 0) SetTargetFPS(fps);
        }
    }

    // Main render loop
    int frames = 0;
    while (!WindowShouldClose()) {
        serrex_render_frame(client);
        frames++;
        if (max_frames > 0 && frames >= max_frames) break;
    }

    if (smoke_test) {
        printf("[serrex_gui] Smoke test passed cleanly! Problem '%s' (Dim %d, Rank %d, Defect %.4f)\n",
               prob->name, prob->dim, client->current_rank, client->current_loss);
    }

    serrex_render_close(client);
    gui_problem_free(prob);
    return 0;
}
#endif
