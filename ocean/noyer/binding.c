#include "noyer.h"
#if __has_include("engine.c")
#include "engine.c"
#include "rewriter.c"
#else
#include "../../src/engine.c"
#include "../../src/rewriter.c"
#endif

#define OBS_SIZE (RAW_OBS_SIZE + OBS_PADDING)
#define NUM_ATNS 1
#define ACT_SIZES {NUM_OPCODES}
#define OBS_TENSOR_T FloatTensor

#define Env Noyer
#include "vecenv.h"

static inline double get_arg_default(Dict* dict, const char* key, double default_val) {
    DictItem* item = dict_get_unsafe(dict, key);
    if (!item) return default_val;
    return item->value;
}

void my_init(Env* env, Dict* kwargs) {
    int benchmark = (int)get_arg_default(kwargs, "benchmark", 0.0);
    int dim = (int)get_arg_default(kwargs, "dim", 8.0);
    int max_steps = (int)get_arg_default(kwargs, "max_steps", 32.0);
    float lambda_init = (float)get_arg_default(kwargs, "lambda", 0.0);
    float step_penalty = (float)get_arg_default(kwargs, "step_penalty", 0.01);
    float shaping_weight = (float)get_arg_default(kwargs, "shaping_weight", 1.0);

    init_noyer_env(env, benchmark, dim, max_steps, lambda_init, step_penalty, shaping_weight);
}

void my_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "lambda_param", log->lambda_param);
    dict_set(out, "obstruction_norm", log->obstruction_norm);
    dict_set(out, "success_rate", log->success_rate);
    dict_set(out, "critical_phase_hit", log->critical_phase_hit);
    dict_set(out, "steps_saved", log->steps_saved);
}
