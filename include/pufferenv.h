#ifndef PUFFERENV_H
#define PUFFERENV_H

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <assert.h>

#ifdef __cplusplus
extern "C" {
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

#ifdef __cplusplus
}
#endif

#endif // PUFFERENV_H
