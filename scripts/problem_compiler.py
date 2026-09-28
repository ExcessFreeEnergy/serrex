#!/usr/bin/env python3
"""
Noyer Problem Compiler:
Compiles Lie group problem instances and symplectic representation targets
into 64-byte aligned binary ProblemDescriptor files.
"""

import argparse
import os
import struct
import numpy as np

MAX_DIM = 16
MAX_COEFFS = MAX_DIM * MAX_DIM
NUM_OPCODES = 15
TORUS_ALPHA = 0.05

TRANSFORM_CONJUGACY_PAIR = 0
TRANSFORM_LEFT_MULT = 1

LOSS_LIE_SOLVABILITY = 0
LOSS_SYMPLECTIC_IDENTITY = 1
LOSS_INVARIANT_SUBSPACE = 2

INVERSE_TABLE_SOLVABLE = [0, 3, 4, 1, 2, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13]
INVERSE_TABLE_SYMPLECTIC = [0, 3, 4, 1, 2, 6, 5, 8, 7, 10, 9, 11, 12, 14, 13]


def build_solvable_isa(dim: int, alpha: float = TORUS_ALPHA):
    gens = [np.eye(dim, dtype=np.float32) for _ in range(NUM_OPCODES)]
    half_dim = dim // 2
    ea = float(np.exp(alpha))
    e_inv = float(np.exp(-alpha))

    # OP_1: Transv_{01}^+
    gens[1][0, 1] += 1.0
    # OP_2: Transv_{10}^+
    gens[2][1, 0] += 1.0
    # OP_3: Transv_{01}^-
    gens[3][0, 1] -= 1.0
    # OP_4: Transv_{10}^-
    gens[4][1, 0] -= 1.0

    # OP_5: SignedSwap_{01}
    gens[5][0, 0] = 0.0
    gens[5][1, 1] = 0.0
    gens[5][0, 1] = 1.0
    gens[5][1, 0] = -1.0

    # OP_6: SignedSwap_{01}^-1
    gens[6][0, 0] = 0.0
    gens[6][1, 1] = 0.0
    gens[6][0, 1] = -1.0
    gens[6][1, 0] = 1.0

    # OP_7: SignedSwap_{0, d/2}
    gens[7][0, 0] = 0.0
    gens[7][half_dim, half_dim] = 0.0
    gens[7][0, half_dim] = 1.0
    gens[7][half_dim, 0] = -1.0

    # OP_8: SignedSwap_{0, d/2}^-1
    gens[8][0, 0] = 0.0
    gens[8][half_dim, half_dim] = 0.0
    gens[8][0, half_dim] = -1.0
    gens[8][half_dim, 0] = 1.0

    # OP_9: SignedBraid^+
    gens[9] = np.zeros((dim, dim), dtype=np.float32)
    for k in range(dim - 1):
        gens[9][k + 1, k] = 1.0
    gens[9][0, dim - 1] = -1.0

    # OP_10: SignedBraid^-
    gens[10] = gens[9].T.copy()

    # OP_11: Transv_{12}^+
    gens[11][1, 2] += 1.0
    # OP_12: Transv_{12}^-
    gens[12][1, 2] -= 1.0

    # OP_13: Cartan^+
    gens[13][0, 0] = ea
    gens[13][1, 1] = e_inv

    # OP_14: Cartan^-
    gens[14][0, 0] = e_inv
    gens[14][1, 1] = ea

    return gens


def build_symplectic_isa(dim: int, alpha: float = TORUS_ALPHA):
    gens = [np.eye(dim, dtype=np.float32) for _ in range(NUM_OPCODES)]
    n = dim // 2
    half_n = n // 2
    ea = float(np.exp(alpha))
    e_inv = float(np.exp(-alpha))

    # OP_1: SympCoord_{01}^+
    gens[1][0, 1] += 1.0
    gens[1][n + 1, n] -= 1.0

    # OP_2: SympCoord_{10}^+
    gens[2][1, 0] += 1.0
    gens[2][n, n + 1] -= 1.0

    # OP_3: SympCoord_{01}^-
    gens[3][0, 1] -= 1.0
    gens[3][n + 1, n] += 1.0

    # OP_4: SympCoord_{10}^-
    gens[4][1, 0] -= 1.0
    gens[4][n, n + 1] += 1.0

    # OP_5: SympMom_0^+
    gens[5][n, 0] += 1.0
    # OP_6: SympMom_0^-
    gens[6][n, 0] -= 1.0

    # OP_7: SympPos_0^+
    gens[7][0, n] += 1.0
    # OP_8: SympPos_0^-
    gens[8][0, n] -= 1.0

    # OP_9: SympRot_0^+: (q0, p0) -> (p0, -q0)
    gens[9][0, 0] = 0.0
    gens[9][n, n] = 0.0
    gens[9][n, 0] = 1.0
    gens[9][0, n] = -1.0

    # OP_10: SympRot_0^-: (q0, p0) -> (-p0, q0)
    gens[10][0, 0] = 0.0
    gens[10][n, n] = 0.0
    gens[10][n, 0] = -1.0
    gens[10][0, n] = 1.0

    # OP_11: SympPairSwap_{01}
    gens[11][0, 0] = 0.0
    gens[11][1, 1] = 0.0
    gens[11][0, 1] = 1.0
    gens[11][1, 0] = 1.0
    gens[11][n, n] = 0.0
    gens[11][n + 1, n + 1] = 0.0
    gens[11][n, n + 1] = 1.0
    gens[11][n + 1, n] = 1.0

    # OP_12: SympPairSwap_{0, n/2}
    gens[12][0, 0] = 0.0
    gens[12][half_n, half_n] = 0.0
    gens[12][0, half_n] = 1.0
    gens[12][half_n, 0] = 1.0
    gens[12][n, n] = 0.0
    gens[12][n + half_n, n + half_n] = 0.0
    gens[12][n, n + half_n] = 1.0
    gens[12][n + half_n, n] = 1.0

    # OP_13: SympTorus^+
    gens[13][0, 0] = ea
    gens[13][n, n] = e_inv

    # OP_14: SympTorus^-
    gens[14][0, 0] = e_inv
    gens[14][n, n] = ea

    return gens


def compile_problem(problem_type: str, dim: int, out_path: str, max_steps: int = 64):
    assert dim % 2 == 0, "Dimension must be even"
    assert dim <= MAX_DIM, f"Dimension must be <= {MAX_DIM}"

    state_a = np.zeros(MAX_COEFFS, dtype=np.float32)
    state_b = np.zeros(MAX_COEFFS, dtype=np.float32)
    target_mask = np.zeros(MAX_COEFFS, dtype=np.float32)

    if problem_type == "solvable":
        problem_id = 1
        benchmark_id = 0
        transform_type = TRANSFORM_CONJUGACY_PAIR
        loss_mode = LOSS_LIE_SOLVABILITY
        inv_table = INVERSE_TABLE_SOLVABLE
        gens = build_solvable_isa(dim)

        # Canonical upper triangular nilpotent A0
        a0 = np.zeros((dim, dim), dtype=np.float32)
        for i in range(dim - 1):
            a0[i, i + 1] = 1.0
        # Diagonal B0
        b0 = np.zeros((dim, dim), dtype=np.float32)
        for i in range(dim):
            b0[i, i] = float(dim - 1 - i)

        state_a[:dim * dim] = a0.flatten()
        state_b[:dim * dim] = b0.flatten()
        target_mask[:dim * dim] = np.eye(dim, dtype=np.float32).flatten()

    elif problem_type == "symplectic":
        problem_id = 2
        benchmark_id = 1
        transform_type = TRANSFORM_LEFT_MULT
        loss_mode = LOSS_SYMPLECTIC_IDENTITY
        inv_table = INVERSE_TABLE_SYMPLECTIC
        gens = build_symplectic_isa(dim)

        # Canonical S0 = I_d
        s0 = np.eye(dim, dtype=np.float32)
        n = dim // 2
        j_mat = np.zeros((dim, dim), dtype=np.float32)
        for i in range(n):
            j_mat[i, i + n] = 1.0
            j_mat[i + n, i] = -1.0

        state_a[:dim * dim] = s0.flatten()
        state_b[:dim * dim] = j_mat.flatten()
        target_mask[:dim * dim] = np.eye(dim, dtype=np.float32).flatten()

    else:
        raise ValueError(f"Unknown problem type: {problem_type}")

    # Pack into binary format
    # Header: problem_id (uint32), active_dim (u8), transform_type (u8), loss_mode (u8),
    # max_steps (u8), num_opcodes (u8), benchmark_id (u8), reserved[6] (6 bytes)
    header = struct.pack(
        "<IBBBBBB6s",
        problem_id,
        dim,
        transform_type,
        loss_mode,
        max_steps,
        NUM_OPCODES,
        benchmark_id,
        b"\x00" * 6      # reserved
    )

    # Inverse table + pad (16 bytes)
    inv_bytes = bytes(inv_table) + b"\x00"

    # Matrices
    sa_bytes = state_a.tobytes()
    sb_bytes = state_b.tobytes()
    tm_bytes = target_mask.tobytes()

    # Generators: NUM_OPCODES * MAX_COEFFS floats
    gen_buffer = bytearray()
    for op in range(NUM_OPCODES):
        g_padded = np.zeros(MAX_COEFFS, dtype=np.float32)
        g_padded[:dim * dim] = gens[op].flatten()
        gen_buffer.extend(g_padded.tobytes())

    raw_bytes = header + inv_bytes + sa_bytes + sb_bytes + tm_bytes + bytes(gen_buffer)

    # Pad to 64-byte alignment
    pad_len = (64 - (len(raw_bytes) % 64)) % 64
    final_bytes = raw_bytes + (b"\x00" * pad_len)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(final_bytes)

    print(f"Compiled {problem_type} problem (Dim {dim}) to {out_path} ({len(final_bytes)} bytes, 64-byte aligned).")


def main():
    parser = argparse.ArgumentParser(description="Noyer Lie Group Problem Compiler")
    parser.add_argument("--problem", choices=["solvable", "symplectic"], default="solvable", help="Problem type")
    parser.add_argument("--dim", type=int, default=8, help="Matrix dimension (even integer <= 16)")
    parser.add_argument("--max-steps", type=int, default=64, help="Horizon limit (default 64)")
    parser.add_argument("--out", type=str, default="problems/problem.bin", help="Output path")
    args = parser.parse_args()

    compile_problem(args.problem, args.dim, args.out, args.max_steps)


if __name__ == "__main__":
    main()
