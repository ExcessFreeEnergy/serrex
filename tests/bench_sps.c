#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>

#include "noyer.h"
#include "../ocean/noyer/noyer.h"

#define NUM_ENVS 4096
#define TOTAL_STEPS_PER_ENV 10000 // 4096 * 10000 = 40,960,000 steps!

int main(int argc, char** argv) {
    int benchmark = 0;
    int dim = 8;
    int num_threads = omp_get_max_threads();

    if (argc > 1) benchmark = atoi(argv[1]);
    if (argc > 2) dim = atoi(argv[2]);
    if (argc > 3) num_threads = atoi(argv[3]);

    omp_set_num_threads(num_threads);

    printf("============================================================\n");
    printf("  PROJECT NOYER: 4096-Parallel Vector SPS Benchmark\n");
    printf("============================================================\n");
    printf("Envs: %d | Benchmark: %d | Dim: %d | OpenMP Threads: %d\n",
           NUM_ENVS, benchmark, dim, num_threads);

    Noyer* envs = (Noyer*)calloc(NUM_ENVS, sizeof(Noyer));
    float* obs_buffer = (float*)calloc(NUM_ENVS * OBS_SIZE, sizeof(float));
    float* act_buffer = (float*)calloc(NUM_ENVS, sizeof(float));
    float* rew_buffer = (float*)calloc(NUM_ENVS, sizeof(float));
    float* term_buffer = (float*)calloc(NUM_ENVS, sizeof(float));

    // Initialize all 4,096 environments
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < NUM_ENVS; i++) {
        envs[i].observations = obs_buffer + i * OBS_SIZE;
        envs[i].actions = act_buffer + i;
        envs[i].rewards = rew_buffer + i;
        envs[i].terminals = term_buffer + i;
        envs[i].rng = (unsigned int)(1337 + i);

        init_noyer_env(&envs[i], benchmark, dim, 32, 0.2f, 0.01f, 1.0f);
        c_reset(&envs[i]);
    }

    printf("Warmup complete. Running %lld total steps...\n",
           (long long)NUM_ENVS * TOTAL_STEPS_PER_ENV);

    double start_time = omp_get_wtime();

    // High-throughput simulation loop
    for (int step = 0; step < TOTAL_STEPS_PER_ENV; step++) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < NUM_ENVS; i++) {
            // Action sequence: alternating generators and peephole cancels
            envs[i].actions[0] = (float)((step + i) % NUM_OPCODES);
            c_step(&envs[i]);
        }
    }

    double end_time = omp_get_wtime();
    double elapsed = end_time - start_time;
    long long total_steps = (long long)NUM_ENVS * TOTAL_STEPS_PER_ENV;
    double sps = (double)total_steps / elapsed;

    printf("Elapsed Time : %.4f seconds\n", elapsed);
    printf("Total Steps  : %lld\n", total_steps);
    printf("Throughput   : %.2f Million Steps/Sec (%.0f SPS)\n", sps / 1e6, sps);
    printf("============================================================\n");

    free(envs);
    free(obs_buffer);
    free(act_buffer);
    free(rew_buffer);
    free(term_buffer);
    return 0;
}
