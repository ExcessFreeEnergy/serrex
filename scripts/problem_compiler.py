#!/usr/bin/env python3
"""
Noyer Universal Problem Compiler:
Translates mathematical specifications (JSON or built-in certified demos)
into 64-byte aligned binary ProblemDescriptor files (18,496 bytes) and static C structs.
"""

import argparse
import json
import math
import os
import struct
import sys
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
LOSS_SPECTRAL_DIAGONAL = 3

TRANSFORM_MAP = {
    "TRANSFORM_CONJUGACY_PAIR": TRANSFORM_CONJUGACY_PAIR,
    "TRANSFORM_LEFT_MULT": TRANSFORM_LEFT_MULT,
    0: TRANSFORM_CONJUGACY_PAIR,
    1: TRANSFORM_LEFT_MULT,
}

LOSS_MAP = {
    "LOSS_LIE_SOLVABILITY": LOSS_LIE_SOLVABILITY,
    "LOSS_SYMPLECTIC_IDENTITY": LOSS_SYMPLECTIC_IDENTITY,
    "LOSS_INVARIANT_SUBSPACE": LOSS_INVARIANT_SUBSPACE,
    "LOSS_SPECTRAL_DIAGONAL": LOSS_SPECTRAL_DIAGONAL,
    0: LOSS_LIE_SOLVABILITY,
    1: LOSS_SYMPLECTIC_IDENTITY,
    2: LOSS_INVARIANT_SUBSPACE,
    3: LOSS_SPECTRAL_DIAGONAL,
}

INVERSE_TABLE_SOLVABLE = [0, 3, 4, 1, 2, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13]
INVERSE_TABLE_SYMPLECTIC = [0, 3, 4, 1, 2, 6, 5, 8, 7, 10, 9, 11, 12, 14, 13]


def pad_to_avx2(mat: np.ndarray, target_dim: int = 8) -> np.ndarray:
    """Embed sub-8 matrix into upper-left block with identity padding."""
    cur_dim = mat.shape[0]
    if cur_dim >= target_dim:
        return mat
    padded = np.eye(target_dim, dtype=np.float32)
    padded[:cur_dim, :cur_dim] = mat
    return padded


def build_solvable_isa(dim: int, alpha: float = TORUS_ALPHA):
    """Certified 15-Action SL(d) Solvable / Borel Lie algebra ISA."""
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
    """Certified 15-Action Sp(2n) Symplectic ISA."""
    gens = [np.eye(dim, dtype=np.float32) for _ in range(NUM_OPCODES)]
    n = dim // 2
    half_n = n // 2
    ea = float(np.exp(alpha))
    e_inv = float(np.exp(-alpha))

    gens[1][0, 1] += 1.0
    gens[1][n + 1, n] -= 1.0

    gens[2][1, 0] += 1.0
    gens[2][n, n + 1] -= 1.0

    gens[3][0, 1] -= 1.0
    gens[3][n + 1, n] += 1.0

    gens[4][1, 0] -= 1.0
    gens[4][n, n + 1] += 1.0

    gens[5][n, 0] += 1.0
    gens[6][n, 0] -= 1.0

    gens[7][0, n] += 1.0
    gens[8][0, n] -= 1.0

    gens[9][0, 0] = 0.0
    gens[9][n, n] = 0.0
    gens[9][n, 0] = 1.0
    gens[9][0, n] = -1.0

    gens[10][0, 0] = 0.0
    gens[10][n, n] = 0.0
    gens[10][n, 0] = -1.0
    gens[10][0, n] = 1.0

    gens[11][0, 0] = 0.0
    gens[11][1, 1] = 0.0
    gens[11][0, 1] = 1.0
    gens[11][1, 0] = 1.0
    gens[11][n, n] = 0.0
    gens[11][n + 1, n + 1] = 0.0
    gens[11][n, n + 1] = 1.0
    gens[11][n + 1, n] = 1.0

    gens[12][0, 0] = 0.0
    gens[12][half_n, half_n] = 0.0
    gens[12][0, half_n] = 1.0
    gens[12][half_n, 0] = 1.0
    gens[12][n, n] = 0.0
    gens[12][n + half_n, n + half_n] = 0.0
    gens[12][n, n + half_n] = 1.0
    gens[12][n + half_n, n] = 1.0

    gens[13][0, 0] = ea
    gens[13][n, n] = e_inv

    gens[14][0, 0] = e_inv
    gens[14][n, n] = ea

    return gens


def validate_algebra(dim: int, gens: list, inv_table: list):
    """Strict mathematical validation of dimension, invertibility, and non-singularity."""
    assert dim in [8, 16], f"AVX2 kernel requires dim in [8, 16], got {dim}"
    assert len(gens) == NUM_OPCODES, f"Expected {NUM_OPCODES} generators, got {len(gens)}"
    assert len(inv_table) == NUM_OPCODES, f"Expected {NUM_OPCODES} inverse entries, got {len(inv_table)}"

    for i in range(NUM_OPCODES):
        inv_idx = inv_table[i]
        assert 0 <= inv_idx < NUM_OPCODES, f"Invalid inverse index {inv_idx} for op {i}"
        assert inv_table[inv_idx] == i, f"Inverse table is not involutive: inv[{inv_idx}] != {i}"

        gi = gens[i]
        ginv = gens[inv_idx]
        assert gi.shape == (dim, dim), f"Generator {i} shape mismatch: {gi.shape}"

        det = float(np.linalg.det(gi))
        assert abs(det) > 1e-6, f"Generator {i} is singular (det={det})"

        prod = gi @ ginv
        diff = np.max(np.abs(prod - np.eye(dim, dtype=np.float32)))
        assert diff < 1e-4, f"Generator {i} * inv({inv_idx}) != Identity (max diff: {diff})"


def serialize_problem(
    problem_id: int,
    dim: int,
    transform_type: int,
    loss_mode: int,
    max_steps: int,
    benchmark_id: int,
    inv_table: list,
    state_a: np.ndarray,
    state_b: np.ndarray,
    target_mask: np.ndarray,
    gens: list,
    base_norm: float
) -> bytes:
    """Serializes problem into 18,496-byte 64-byte aligned ABI buffer."""
    validate_algebra(dim, gens, inv_table)

    header = struct.pack(
        "<IBBBBBB6s",
        problem_id,
        dim,
        transform_type,
        loss_mode,
        max_steps,
        NUM_OPCODES,
        benchmark_id,
        b"\x00" * 6
    )

    inv_bytes = bytes(inv_table) + b"\x00"

    sa_padded = np.zeros(MAX_COEFFS, dtype=np.float32)
    sa_padded[:dim * dim] = state_a.flatten()

    sb_padded = np.zeros(MAX_COEFFS, dtype=np.float32)
    sb_padded[:dim * dim] = state_b.flatten()

    tm_padded = np.zeros(MAX_COEFFS, dtype=np.float32)
    tm_padded[:dim * dim] = target_mask.flatten()

    gen_buffer = bytearray()
    for op in range(NUM_OPCODES):
        g_padded = np.zeros(MAX_COEFFS, dtype=np.float32)
        g_padded[:dim * dim] = gens[op].flatten()
        gen_buffer.extend(g_padded.tobytes())

    norm_bytes = struct.pack("<f", float(base_norm))
    pad_bytes = b"\x00" * 28

    raw_bytes = header + inv_bytes + sa_padded.tobytes() + sb_padded.tobytes() + tm_padded.tobytes() + bytes(gen_buffer) + norm_bytes + pad_bytes
    assert len(raw_bytes) == 18496, f"Size must be exactly 18496 bytes, got {len(raw_bytes)}"
    assert len(raw_bytes) % 64 == 0, "Buffer must be 64-byte aligned"
    return raw_bytes


def export_to_c(
    problem_id: int,
    dim: int,
    transform_type: int,
    loss_mode: int,
    max_steps: int,
    benchmark_id: int,
    inv_table: list,
    state_a: np.ndarray,
    state_b: np.ndarray,
    target_mask: np.ndarray,
    gens: list,
    base_norm: float,
    var_name: str = "GLOBAL_PROBLEM"
) -> str:
    """Generates copy-pasteable static C struct definition."""
    def fmt_array(arr, indent=8):
        lines = []
        flat = arr.flatten().tolist()
        sp = " " * indent
        for i in range(0, len(flat), 8):
            chunk = ", ".join(f"{x:12.7f}f" for x in flat[i:i + 8])
            lines.append(f"{sp}{chunk},")
        return "\n".join(lines)

    lines = [
        "// Auto-generated by Noyer Problem Compiler",
        '#include "noyer.h"',
        "",
        f"static const ProblemDescriptor {var_name} = {{",
        f"    .problem_id = {problem_id},",
        f"    .active_dim = {dim},",
        f"    .transform_type = {transform_type},",
        f"    .loss_mode = {loss_mode},",
        f"    .max_steps = {max_steps},",
        f"    .num_opcodes = {NUM_OPCODES},",
        f"    .benchmark_id = {benchmark_id},",
        f"    .reserved = {{0}},",
        f"    .inverse_table = {{{', '.join(str(x) for x in inv_table)}}},",
        f"    .pad0 = 0,",
        "    .state_a = {",
    ]

    sa_p = np.zeros(MAX_COEFFS, dtype=np.float32)
    sa_p[:dim * dim] = state_a.flatten()
    lines.append(fmt_array(sa_p))
    lines.append("    },")

    lines.append("    .state_b = {")
    sb_p = np.zeros(MAX_COEFFS, dtype=np.float32)
    sb_p[:dim * dim] = state_b.flatten()
    lines.append(fmt_array(sb_p))
    lines.append("    },")

    lines.append("    .target_mask = {")
    tm_p = np.zeros(MAX_COEFFS, dtype=np.float32)
    tm_p[:dim * dim] = target_mask.flatten()
    lines.append(fmt_array(tm_p))
    lines.append("    },")

    lines.append("    .generators = {")
    for op in range(NUM_OPCODES):
        g_p = np.zeros(MAX_COEFFS, dtype=np.float32)
        g_p[:dim * dim] = gens[op].flatten()
        lines.append(f"        // G_{op}")
        lines.append("        {")
        lines.append(fmt_array(g_p, indent=12))
        lines.append("        },")
    lines.append("    },")
    lines.append(f"    .base_norm = {base_norm:.7f}f,")
    lines.append("    .pad1 = {0}")
    lines.append("};")
    lines.append("")
    return "\n".join(lines)


def export_to_json(
    problem_id: int,
    dim: int,
    transform_type: int,
    loss_mode: int,
    max_steps: int,
    benchmark_id: int,
    inv_table: list,
    state_a: np.ndarray,
    state_b: np.ndarray,
    target_mask: np.ndarray,
    gens: list,
    name: str = "custom_problem"
) -> str:
    """Exports specification dictionary to formatted JSON."""
    data = {
        "problem_id": problem_id,
        "name": name,
        "active_dim": dim,
        "transform_type": "TRANSFORM_CONJUGACY_PAIR" if transform_type == 0 else "TRANSFORM_LEFT_MULT",
        "loss_mode": [
            "LOSS_LIE_SOLVABILITY",
            "LOSS_SYMPLECTIC_IDENTITY",
            "LOSS_INVARIANT_SUBSPACE",
            "LOSS_SPECTRAL_DIAGONAL"
        ][loss_mode],
        "max_steps": max_steps,
        "benchmark_id": benchmark_id,
        "inverse_table": inv_table,
        "canonical_a": state_a.tolist(),
        "canonical_b": state_b.tolist(),
        "target_mask": target_mask.tolist(),
        "generators": [g.tolist() for g in gens]
    }
    return json.dumps(data, indent=2)


def make_demo_jacobson(dim: int = 8, max_steps: int = 64):
    """Archetype 1: Jacobson's Lemma / Lie Solvability."""
    assert dim in [8, 16]
    problem_id = 101
    benchmark_id = 0
    transform_type = TRANSFORM_CONJUGACY_PAIR
    loss_mode = LOSS_LIE_SOLVABILITY
    inv_table = INVERSE_TABLE_SOLVABLE
    gens = build_solvable_isa(dim)

    a0 = np.zeros((dim, dim), dtype=np.float32)
    for i in range(dim - 1):
        a0[i, i + 1] = 1.0

    b0 = np.zeros((dim, dim), dtype=np.float32)
    for i in range(dim):
        b0[i, i] = float(dim - 1 - i)

    target_mask = np.eye(dim, dtype=np.float32)
    base_norm = float(np.sum(a0 * a0) + np.sum(b0 * b0))

    return problem_id, dim, transform_type, loss_mode, max_steps, benchmark_id, inv_table, a0, b0, target_mask, gens, base_norm, "jacobson_solvability"


def make_demo_c4_spectral(dim: int = 8, max_steps: int = 64):
    """Archetype 4: Cyclic Group C4 Character Diagonalization."""
    assert dim in [8, 16]
    problem_id = 102
    benchmark_id = 0
    transform_type = TRANSFORM_CONJUGACY_PAIR
    loss_mode = LOSS_SPECTRAL_DIAGONAL
    inv_table = INVERSE_TABLE_SOLVABLE
    gens = build_solvable_isa(dim)

    # C4 cyclic shift matrix in upper 4x4 block, identity padded
    c4 = np.zeros((4, 4), dtype=np.float32)
    c4[0, 3] = 1.0
    c4[1, 0] = 1.0
    c4[2, 1] = 1.0
    c4[3, 2] = 1.0
    a0 = pad_to_avx2(c4, dim)

    # Fourier dual grading operator B0
    b0 = np.zeros((dim, dim), dtype=np.float32)
    for i in range(dim):
        b0[i, i] = float(i)

    target_mask = np.eye(dim, dtype=np.float32)
    base_norm = float(np.sum(a0 * a0) + np.sum(b0 * b0))

    return problem_id, dim, transform_type, loss_mode, max_steps, benchmark_id, inv_table, a0, b0, target_mask, gens, base_norm, "c4_spectral_diagonalization"


def make_demo_symplectic(dim: int = 8, max_steps: int = 64):
    """Archetype 2: Symplectic Invariant Recovery Sp(2n)."""
    assert dim in [8, 16]
    problem_id = 103
    benchmark_id = 1
    transform_type = TRANSFORM_LEFT_MULT
    loss_mode = LOSS_SYMPLECTIC_IDENTITY
    inv_table = INVERSE_TABLE_SYMPLECTIC
    gens = build_symplectic_isa(dim)

    s0 = np.eye(dim, dtype=np.float32)
    n = dim // 2
    j_mat = np.zeros((dim, dim), dtype=np.float32)
    for i in range(n):
        j_mat[i, i + n] = 1.0
        j_mat[i + n, i] = -1.0

    target_mask = np.eye(dim, dtype=np.float32)
    base_norm = float(dim)

    return problem_id, dim, transform_type, loss_mode, max_steps, benchmark_id, inv_table, s0, j_mat, target_mask, gens, base_norm, "symplectic_recovery"


def compile_spec(spec_data: dict, default_dim: int = 8, default_max_steps: int = 64):
    """Parses JSON specification into validated problem matrices."""
    raw_dim = int(spec_data.get("active_dim", default_dim))
    dim = 8 if raw_dim <= 8 else 16

    problem_id = int(spec_data.get("problem_id", 1))
    benchmark_id = int(spec_data.get("benchmark_id", 0))
    max_steps = int(spec_data.get("max_steps", default_max_steps))
    name = spec_data.get("name", "custom_problem")

    tt_str = spec_data.get("transform_type", "TRANSFORM_CONJUGACY_PAIR")
    transform_type = TRANSFORM_MAP.get(tt_str, TRANSFORM_CONJUGACY_PAIR)

    lm_str = spec_data.get("loss_mode", "LOSS_LIE_SOLVABILITY")
    loss_mode = LOSS_MAP.get(lm_str, LOSS_LIE_SOLVABILITY)

    inv_table = list(spec_data.get("inverse_table", INVERSE_TABLE_SOLVABLE))

    a_raw = np.array(spec_data.get("canonical_a", np.eye(raw_dim)), dtype=np.float32)
    b_raw = np.array(spec_data.get("canonical_b", np.eye(raw_dim)), dtype=np.float32)
    tm_raw = np.array(spec_data.get("target_mask", np.eye(raw_dim)), dtype=np.float32)

    state_a = pad_to_avx2(a_raw, dim)
    state_b = pad_to_avx2(b_raw, dim)
    target_mask = pad_to_avx2(tm_raw, dim)

    gens_raw = spec_data.get("generators", None)
    if gens_raw:
        gens = [pad_to_avx2(np.array(g, dtype=np.float32), dim) for g in gens_raw]
    else:
        gens = build_solvable_isa(dim) if transform_type == TRANSFORM_CONJUGACY_PAIR else build_symplectic_isa(dim)

    base_norm = float(np.sum(state_a * state_a) + np.sum(state_b * state_b))
    if base_norm < 1e-4:
        base_norm = float(dim)

    return problem_id, dim, transform_type, loss_mode, max_steps, benchmark_id, inv_table, state_a, state_b, target_mask, gens, base_norm, name


def main():
    parser = argparse.ArgumentParser(description="Noyer Universal Problem Compiler")
    parser.add_argument("--spec", type=str, help="JSON specification file path, or '-' for stdin")
    parser.add_argument("--demo-jacobson", action="store_true", help="Compile Jacobson's Lemma Lie Solvability demo")
    parser.add_argument("--demo-c4-spectral", action="store_true", help="Compile Cyclic C4 Spectral Diagonalization demo")
    parser.add_argument("--demo-symplectic", action="store_true", help="Compile Symplectic Invariant Recovery demo")
    parser.add_argument("--dim", type=int, default=8, choices=[8, 16], help="Matrix dimension (8 or 16)")
    parser.add_argument("--max-steps", type=int, default=64, help="Episode horizon limit (default 64)")
    parser.add_argument("--out", type=str, default="problems/problem.bin", help="Output .bin file path")
    parser.add_argument("--export-c", type=str, help="Export copy-pasteable static C struct to file")
    parser.add_argument("--export-json", type=str, help="Export JSON specification to file")

    args = parser.parse_args()

    if args.demo_jacobson:
        prob = make_demo_jacobson(args.dim, args.max_steps)
    elif args.demo_c4_spectral:
        prob = make_demo_c4_spectral(args.dim, args.max_steps)
    elif args.demo_symplectic:
        prob = make_demo_symplectic(args.dim, args.max_steps)
    elif args.spec:
        if args.spec == "-":
            content = sys.stdin.read()
        else:
            with open(args.spec, "r") as f:
                content = f.read()
        spec_data = json.loads(content)
        prob = compile_spec(spec_data, default_dim=args.dim, default_max_steps=args.max_steps)
    else:
        # Default to Jacobson demo if no flags specified
        prob = make_demo_jacobson(args.dim, args.max_steps)

    pid, dim, tt, lm, ms, bid, inv_tab, sa, sb, tm, gens, bnorm, name = prob

    bin_bytes = serialize_problem(pid, dim, tt, lm, ms, bid, inv_tab, sa, sb, tm, gens, bnorm)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(bin_bytes)
    print(f"[Compiler] Compiled '{name}' (Dim {dim}, Mode {lm}) to {args.out} ({len(bin_bytes)} bytes, 64-byte aligned).")

    if args.export_c:
        c_code = export_to_c(pid, dim, tt, lm, ms, bid, inv_tab, sa, sb, tm, gens, bnorm)
        os.makedirs(os.path.dirname(os.path.abspath(args.export_c)), exist_ok=True)
        with open(args.export_c, "w") as f:
            f.write(c_code)
        print(f"[Compiler] Exported C struct to {args.export_c}")

    if args.export_json:
        json_str = export_to_json(pid, dim, tt, lm, ms, bid, inv_tab, sa, sb, tm, gens, name=name)
        os.makedirs(os.path.dirname(os.path.abspath(args.export_json)), exist_ok=True)
        with open(args.export_json, "w") as f:
            f.write(json_str)
        print(f"[Compiler] Exported JSON spec to {args.export_json}")


if __name__ == "__main__":
    main()
