#include "rewriter.h"

int peephole_push(
    uint8_t* tape,
    int* tape_len,
    int max_len,
    uint8_t op,
    const uint8_t* inv_table
) {
    if (op == OP_NOOP) {
        return 0; // Identity action does not alter group state
    }

    if (*tape_len > 0) {
        uint8_t prev_op = tape[*tape_len - 1];
        if (op == inv_table[prev_op]) {
            // Cancel with previous operator: G * G^{-1} = I
            (*tape_len)--;
            return -1;
        }
    }

    if (*tape_len < max_len) {
        tape[(*tape_len)++] = op;
        return 1;
    }

    return 0;
}

int rewrite_tape(
    uint8_t* tape,
    int len,
    const uint8_t* inv_table
) {
    if (len <= 0) return 0;

    int top = 0; // write pointer (stack)
    for (int i = 0; i < len; i++) {
        uint8_t op = tape[i];
        if (op == OP_NOOP) continue;

        if (top > 0 && op == inv_table[tape[top - 1]]) {
            top--; // Pop cancellation
        } else {
            tape[top++] = op;
        }
    }
    return top;
}
