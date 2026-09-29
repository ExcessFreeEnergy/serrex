#!/usr/bin/env python3
"""
Noyer Universal Problem Compiler (CLI script).
Translates mathematical specifications (JSON or built-in certified demos)
into 64-byte aligned binary ProblemDescriptor files (18,496 bytes) and static C structs.
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Ensure src/ is on sys.path
src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from noyer.compiler import (
    MAX_DIM,
    MAX_COEFFS,
    NUM_OPCODES,
    TORUS_ALPHA,
    TRANSFORM_CONJUGACY_PAIR,
    TRANSFORM_LEFT_MULT,
    LOSS_LIE_SOLVABILITY,
    LOSS_SYMPLECTIC_IDENTITY,
    LOSS_INVARIANT_SUBSPACE,
    LOSS_SPECTRAL_DIAGONAL,
    TRANSFORM_MAP,
    LOSS_MAP,
    INVERSE_TABLE_SOLVABLE,
    INVERSE_TABLE_SYMPLECTIC,
    pad_to_avx2,
    build_solvable_isa,
    build_symplectic_isa,
    validate_algebra,
    serialize_problem,
    export_to_c,
    export_to_json,
    compile_spec,
    compile_problem_spec,
    strip_json_comments,
)


def make_demo_jacobson(dim: int = 8, max_steps: int = 64):
    """Archetype 1: Jacobson's Lemma / Lie Solvability."""
    import numpy as np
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

    return problem_id, dim, transform_type, loss_mode, max_steps, benchmark_id, inv_table, a0, b0, target_mask, gens, base_norm, 0, "jacobson_solvability"


def make_demo_c4_spectral(dim: int = 8, max_steps: int = 64):
    """Archetype 4: Cyclic Group C4 Character Diagonalization."""
    import numpy as np
    assert dim in [8, 16]
    problem_id = 102
    benchmark_id = 0
    transform_type = TRANSFORM_CONJUGACY_PAIR
    loss_mode = LOSS_SPECTRAL_DIAGONAL
    inv_table = INVERSE_TABLE_SOLVABLE
    gens = build_solvable_isa(dim)

    c4 = np.zeros((4, 4), dtype=np.float32)
    c4[0, 3] = 1.0
    c4[1, 0] = 1.0
    c4[2, 1] = 1.0
    c4[3, 2] = 1.0
    a0 = pad_to_avx2(c4, dim)

    b0 = np.zeros((dim, dim), dtype=np.float32)
    for i in range(dim):
        b0[i, i] = float(i)

    target_mask = np.eye(dim, dtype=np.float32)
    base_norm = float(np.sum(a0 * a0) + np.sum(b0 * b0))

    return problem_id, dim, transform_type, loss_mode, max_steps, benchmark_id, inv_table, a0, b0, target_mask, gens, base_norm, 0, "c4_spectral_diagonalization"


def make_demo_symplectic(dim: int = 8, max_steps: int = 64):
    """Archetype 2: Symplectic Invariant Recovery Sp(2n)."""
    import numpy as np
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

    return problem_id, dim, transform_type, loss_mode, max_steps, benchmark_id, inv_table, s0, j_mat, target_mask, gens, base_norm, 0, "symplectic_recovery"


def main():
    parser = argparse.ArgumentParser(description="Noyer Universal Problem Compiler")
    parser.add_argument("--spec", type=str, help="JSON specification file path, or '-' for stdin")
    parser.add_argument("--demo-jacobson", action="store_true", help="Compile Jacobson's Lemma Lie Solvability demo")
    parser.add_argument("--demo-c4-spectral", action="store_true", help="Compile Cyclic C4 Spectral Diagonalization demo")
    parser.add_argument("--demo-symplectic", action="store_true", help="Compile Symplectic Invariant Recovery demo")
    parser.add_argument("--dim", type=int, default=8, choices=[8, 16], help="Matrix dimension (8 or 16)")
    parser.add_argument("--max-steps", type=int, default=64, help="Episode horizon limit (default 64)")
    parser.add_argument("--out", type=str, default="build/problems/problem.bin", help="Output .bin file path")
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
        spec_data = json.loads(strip_json_comments(content))
        prob = compile_spec(spec_data, default_dim=args.dim, default_max_steps=args.max_steps)
    else:
        prob = make_demo_jacobson(args.dim, args.max_steps)

    pid, dim, tt, lm, ms, bid, inv_tab, sa, sb, tm, gens, bnorm, is_inst, name = prob

    bin_bytes = serialize_problem(pid, dim, tt, lm, ms, bid, inv_tab, sa, sb, tm, gens, bnorm, is_instance=is_inst)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(bin_bytes)
    print(f"[Compiler] Compiled '{name}' (Dim {dim}, Mode {lm}, Inst {is_inst}) to {args.out} ({len(bin_bytes)} bytes, 64-byte aligned).")

    if args.export_c:
        c_code = export_to_c(pid, dim, tt, lm, ms, bid, inv_tab, sa, sb, tm, gens, bnorm, is_instance=is_inst)
        os.makedirs(os.path.dirname(os.path.abspath(args.export_c)), exist_ok=True)
        with open(args.export_c, "w") as f:
            f.write(c_code)
        print(f"[Compiler] Exported C struct to {args.export_c}")

    if args.export_json:
        json_str = export_to_json(pid, dim, tt, lm, ms, bid, inv_tab, sa, sb, tm, gens, is_instance=is_inst, name=name)
        os.makedirs(os.path.dirname(os.path.abspath(args.export_json)), exist_ok=True)
        with open(args.export_json, "w") as f:
            f.write(json_str)
        print(f"[Compiler] Exported JSON spec to {args.export_json}")


if __name__ == "__main__":
    main()
