#ifndef NOYER_REWRITER_H
#define NOYER_REWRITER_H

#include "noyer_core.h"
#include "opcodes.h"
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Online peephole push with O(1) inverse cancellation
// Returns:
//  -1 : Action cancelled previous action (tape shortened)
//   0 : OP_NOOP ignored (tape unchanged)
//   1 : Action pushed to tape (tape lengthened)
int peephole_push(
    uint8_t* tape,
    int* tape_len,
    int max_len,
    uint8_t op,
    const uint8_t* inv_table
);

// In-place multi-pass stack reduction on any tape
// Returns new reduced tape length
int rewrite_tape(
    uint8_t* tape,
    int len,
    const uint8_t* inv_table
);

#ifdef __cplusplus
}
#endif

#endif // NOYER_REWRITER_H
