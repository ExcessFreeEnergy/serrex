#include <stdio.h>
#include <time.h>
#include "noyer.h"
#if __has_include("engine.c")
#include "engine.c"
#include "rewriter.c"
#else
#include "../../src/engine.c"
#include "../../src/rewriter.c"
#endif

static Noyer* g_env = NULL;

static void demo_cleanup(void) {
    if (g_env == NULL) return;
    free(g_env->observations);
    free(g_env->actions);
    free(g_env->rewards);
    free(g_env->terminals);
    c_close(g_env);
    g_env = NULL;
}

int main(int argc, char** argv) {
    int benchmark = 0;
    int dim = 8;
    float lambda = 0.3f;

    if (argc > 1) benchmark = atoi(argv[1]);
    if (argc > 2) dim = atoi(argv[2]);
    if (argc > 3) lambda = (float)atof(argv[3]);
    if (argc > 4) {
        printf("Loading custom problem descriptor: %s\n", argv[4]);
        load_problem_descriptor(argv[4]);
    }

    printf("Starting Noyer Standalone Demo...\n");
    printf("Benchmark: %d, Dim: %d, Initial Lambda: %.2f\n", benchmark, dim, lambda);

    srand((unsigned)time(NULL));
    Noyer env;
    g_env = &env;
    atexit(demo_cleanup);

    init_noyer_env(&env, benchmark, dim, 64, lambda, 0.01f, 0.05f);
    env.rng = (unsigned int)time(NULL);

    env.observations = (float*)calloc(OBS_SIZE, sizeof(float));
    env.actions = (float*)calloc(1, sizeof(float));
    env.rewards = (float*)calloc(1, sizeof(float));
    env.terminals = (float*)calloc(1, sizeof(float));

    c_reset(&env);

#if defined(PLATFORM_DESKTOP)
    while (!WindowShouldClose()) {
        c_render(&env);
    }
#else
    printf("Headless step test: initial loss = %f\n", env.prev_loss);
    for (int t = 0; t < 10; t++) {
        env.actions[0] = (float)(t % NUM_OPCODES);
        c_step(&env);
        printf("Step %d: action = %d, reward = %f, term = %f, loss = %f\n",
               t + 1, (int)env.actions[0], env.rewards[0], env.terminals[0], env.prev_loss);
    }
#endif

    demo_cleanup();
    printf("Noyer Standalone Demo completed successfully.\n");
    return 0;
}
