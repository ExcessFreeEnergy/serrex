#ifndef NOYER_INI_H
#define NOYER_INI_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include "pufferenv.h"

// Trim leading and trailing whitespace
static inline char* ini_trim(char* s) {
    while (isspace((unsigned char)*s)) s++;
    if (*s == 0) return s;
    char* end = s + strlen(s) - 1;
    while (end > s && isspace((unsigned char)*end)) end--;
    end[1] = '\0';
    return s;
}

// Simple INI file parser that loads key = value into Dict
static inline int parse_ini_file(const char* filepath, Dict* dict) {
    FILE* fp = fopen(filepath, "r");
    if (!fp) return -1;

    char line[512];
    char current_section[64] = "";

    while (fgets(line, sizeof(line), fp)) {
        char* trimmed = ini_trim(line);
        if (trimmed[0] == '#' || trimmed[0] == ';' || trimmed[0] == '\0') {
            continue;
        }

        // Section header
        if (trimmed[0] == '[' && trimmed[strlen(trimmed) - 1] == ']') {
            trimmed[strlen(trimmed) - 1] = '\0';
            strncpy(current_section, ini_trim(trimmed + 1), sizeof(current_section) - 1);
            current_section[sizeof(current_section) - 1] = '\0';
            continue;
        }

        // Key = Value
        char* eq = strchr(trimmed, '=');
        if (eq) {
            *eq = '\0';
            char* key = ini_trim(trimmed);
            char* val_str = ini_trim(eq + 1);

            // Strip inline comments
            char* comment = strchr(val_str, '#');
            if (comment) {
                *comment = '\0';
                val_str = ini_trim(val_str);
            }

            char* endptr;
            double val = strtod(val_str, &endptr);
            // If string was not a pure number, store strdup in ptr
            char full_key[128];
            if (strlen(current_section) > 0) {
                snprintf(full_key, sizeof(full_key), "%s.%s", current_section, key);
            } else {
                snprintf(full_key, sizeof(full_key), "%s", key);
            }

            char* key_copy = strdup(full_key);
            dict_set(dict, key_copy, val);
            // Also store unqualified key if in env or base
            if (strcmp(current_section, "env") == 0 || strcmp(current_section, "base") == 0) {
                dict_set(dict, strdup(key), val);
            }
        }
    }

    fclose(fp);
    return 0;
}

#endif // NOYER_INI_H
