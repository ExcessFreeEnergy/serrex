#ifndef PUFFERENV_H
#define PUFFERENV_H

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <assert.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

// Base observation type default (overridden by env headers if needed)
#ifndef PUF_OBS_T_DEFINED
typedef float obs_t;
#define PUF_OBS_T_DEFINED
#endif

// Forward struct declarations for PufferLib 5.0 ABI
typedef struct Env Env;
typedef struct Log Log;

typedef struct Agent {
    obs_t* observations;
    float* actions;
    float* rewards;
    float* terminals;
    unsigned char* action_mask;
    int policy;
} Agent;

#define PUF_CPU 0
#define PUF_GPU 1
#ifndef PUF_BACKEND
#define PUF_BACKEND PUF_CPU
#endif

// Dict types for PufferLib keyword arguments and telemetry logging
typedef struct {
    const char* key;
    double value;
    void* ptr;
} DictItem;

typedef struct {
    DictItem* items;
    int size;
    int capacity;
} Dict;

static inline Dict* create_dict(int capacity) {
    Dict* dict = (Dict*)calloc(1, sizeof(Dict));
    dict->capacity = capacity;
    dict->items = (DictItem*)calloc(capacity, sizeof(DictItem));
    return dict;
}

static inline void free_dict(Dict* dict) {
    if (!dict) return;
    if (dict->items) free(dict->items);
    free(dict);
}

static inline DictItem* dict_get_unsafe(Dict* dict, const char* key) {
    if (!dict || !dict->items) return NULL;
    for (int i = 0; i < dict->size; i++) {
        if (dict->items[i].key && strcmp(dict->items[i].key, key) == 0) {
            return &dict->items[i];
        }
    }
    return NULL;
}

static inline DictItem* dict_get(Dict* dict, const char* key) {
    DictItem* item = dict_get_unsafe(dict, key);
    if (item == NULL) {
        fprintf(stderr, "dict_get failed to find key: %s\n", key);
    }
    assert(item != NULL);
    return item;
}

static inline double dict_get_default(Dict* dict, const char* key, double default_val) {
    DictItem* item = dict_get_unsafe(dict, key);
    if (item == NULL) return default_val;
    return item->value;
}

static inline void dict_set(Dict* dict, const char* key, double value) {
    assert(dict != NULL);
    DictItem* item = dict_get_unsafe(dict, key);
    if (item != NULL) {
        item->value = value;
        return;
    }
    assert(dict->size < dict->capacity);
    dict->items[dict->size].key = key;
    dict->items[dict->size].value = value;
    dict->items[dict->size].ptr = NULL;
    dict->size++;
}

static inline void dict_set_str(Dict* dict, const char* key, const char* str_val) {
    assert(dict != NULL);
    DictItem* item = dict_get_unsafe(dict, key);
    if (item != NULL) {
        item->ptr = (void*)str_val;
        return;
    }
    assert(dict->size < dict->capacity);
    dict->items[dict->size].key = key;
    dict->items[dict->size].value = 0.0;
    dict->items[dict->size].ptr = (void*)str_val;
    dict->size++;
}

// Canonical PufferLib 5.0 C Environment Interface Declarations
void puf_init(Env* env, Dict* kwargs);
void puf_reset(Env* env);
void puf_step(Env* env);
void puf_render(Env* env);
void puf_close(Env* env);
void puf_log(Log* log, Dict* out);

#ifndef PUF_HAS_BOT_POLICY
static inline void puf_set_bot_policy(Env* env, int bot_policy) {
    (void)env;
    (void)bot_policy;
}
#endif

// Fast AVX2 BF16 conversion utilities
typedef uint16_t bf16;

static inline bf16 f32_to_bf16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    return (uint16_t)(bits >> 16);
}

static inline float bf16_to_f32(bf16 b) {
    uint32_t bits = (uint32_t)b << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

#if defined(__AVX2__)
static inline void store_f32x8_as_bf16(bf16* dst, __m256 v) {
    __m256i vi = _mm256_srli_epi32(_mm256_castps_si256(v), 16);
    __m128i lo = _mm256_castsi256_si128(vi);
    __m128i hi = _mm256_extracti128_si256(vi, 1);
    _mm_storeu_si128((__m128i*)dst, _mm_packus_epi32(lo, hi));
}
#endif

#ifdef __cplusplus
}
#endif

#endif // PUFFERENV_H
