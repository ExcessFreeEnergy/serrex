#ifndef SERREX_RENDER_H
#define SERREX_RENDER_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

#if __has_include("raylib.h")
#include "raylib.h"
#elif __has_include("raylib-5.5_linux_amd64/include/raylib.h")
#include "raylib-5.5_linux_amd64/include/raylib.h"
#else
#error "raylib.h not found"
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define MAX_GUI_DIM 64
#define MAX_GUI_GENERATORS 64
#define MAX_SPARKS 256
#define SERREX_GUI_MAGIC 0x4E594755 // "NYGU"

// Dynamic problem carrier for GUI supporting any d in [2, 64]
typedef struct {
    char name[64];
    int dim;
    int num_generators;
    int loss_mode;
    int algebra_type;
    int target_rank;
    int max_steps;
    float base_norm;

    float* mat_a;           // dim * dim (initial frame S0)
    float* mat_b;           // dim * dim
    float* target_mat;      // dim * dim
    float* generators;      // num_generators * dim * dim
    float* log_generators;  // num_generators * dim * dim (Lie algebra log(G_k))
    uint8_t* is_singular;   // num_generators
    char generator_names[MAX_GUI_GENERATORS][32];
} GuiProblem;

// Procedural 2D node layout on the Symmetry Wheel
typedef struct {
    int dim;
    int num_rings;
    float center_x;
    float center_y;
    float radii[4];
    int nodes_per_ring[4];
    float polar_theta[MAX_GUI_DIM];
    float polar_radius[MAX_GUI_DIM];
    Vector2 node_positions[MAX_GUI_DIM];
    int ring_idx[MAX_GUI_DIM];
} NodeLayout;

// Spark particle along permutation tracks
typedef struct {
    float start_theta;
    float end_theta;
    float radius;
    float progress;     // 0.0 -> 1.0
    float speed;
    Color color;
    bool active;
    bool is_converging;
    Vector2 target_pos;
} Spark;

// Client structure adhering to PufferLib Ocean convention
typedef struct Client {
    int window_width;
    int window_height;
    int canvas_width;
    int canvas_height;
    RenderTexture2D canvas;

    GuiProblem* problem;
    NodeLayout layout;

    // Simulation / Replay state
    float* current_s;       // dim * dim
    float* prev_s;          // dim * dim
    float* render_s;        // dim * dim (interpolated matrix for HUD)
    int current_step;
    int last_action;
    int current_rank;
    float current_loss;
    float score;
    bool solved;
    bool rank_collapse;

    // Lie Geodesic & Fractional Turn Animation
    bool animating;
    float anim_progress;    // xi in [0.0, 1.0]
    float anim_speed;       // step per frame
    int anim_action;

    // Sparks
    Spark sparks[MAX_SPARKS];
    int spark_count;

    // Trajectory replay
    uint8_t* trajectory;
    int trajectory_len;
    int trajectory_cursor;
    bool autoplay;
    float autoplay_timer;
    float autoplay_interval;

    // Controls & Status
    char status_msg[128];
    float status_timer;
} Client;

// Forward declaration of Serrex environment from serrex.h
typedef struct Env Env;
typedef struct Env Serrex;

// Problem loaders
GuiProblem* gui_problem_create(int dim, int num_generators);
void gui_problem_free(GuiProblem* prob);
GuiProblem* gui_problem_load_gui_bin(const char* filepath);
GuiProblem* gui_problem_from_descriptor(const void* problem_desc_ptr);

// Lifecycle
Client* serrex_render_create(GuiProblem* prob, int win_w, int win_h);
void serrex_render_close(Client* client);
void serrex_render_load_trajectory(Client* client, const uint8_t* tape, int len);
void serrex_render_step_action(Client* client, int action);
void serrex_render_reset(Client* client);
void serrex_render_frame(Client* client);

// Bridge for serrex.c c_render / c_close
void serrex_bridge_render(Serrex* env);
void serrex_bridge_close(Serrex* env);

#ifdef __cplusplus
}
#endif

#endif // SERREX_RENDER_H
