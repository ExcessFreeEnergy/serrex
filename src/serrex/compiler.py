"""
Serrex Problem Ingestion & Universal Compiler:
Translates mathematical specifications (JSON or built-in certified demos)
into 64-byte aligned binary ProblemDescriptor files (18,496 bytes) and static C structs.
"""

import json
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np


def strip_json_comments(text: str) -> str:
    """Strips C-style (// and /* */) and hash (#) comments from JSON text, preserving strings."""
    pattern = r'(/\*.*?\*/)|(//[^\r\n]*)|(#[^\r\n]*)|("(?:\\.|[^"\\])*")'

    def replace(match):
        if match.group(4) is not None:
            return match.group(4)
        return ""

    return re.sub(pattern, replace, text, flags=re.DOTALL)


def load_json_spec(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Loads problem specification from file or dict, transparently stripping comments."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Problem specification not found: {path}")
        with open(path, encoding="utf-8") as f:
            content = f.read()
        return json.loads(strip_json_comments(content))
    elif isinstance(source, dict):
        return source
    else:
        raise TypeError(f"Expected file path or dict, got {type(source)}")


MAX_DIM = 16
MAX_COEFFS = MAX_DIM * MAX_DIM
NUM_OPCODES = 15
TORUS_ALPHA = 0.05

TRANSFORM_CONJUGACY_PAIR = 0
TRANSFORM_LEFT_MULT = 1
TRANSFORM_DISCRETE_VECTOR = 2

LOSS_LIE_SOLVABILITY = 0
LOSS_SYMPLECTIC_IDENTITY = 1
LOSS_INVARIANT_SUBSPACE = 2
LOSS_SPECTRAL_DIAGONAL = 3
LOSS_TARGET_MATRIX = 4
LOSS_SUBSPACE_CONTAINMENT = 5
LOSS_PAIRWISE_SYNCHRONIZING = 6
LOSS_IMAGE_DEFECT = 7
LOSS_DISCRETE_HAMMING = 8

ALGEBRA_GROUP = 0
ALGEBRA_MONOID = 1

NO_INVERSE = 255

TRANSFORM_MAP = {
    "TRANSFORM_CONJUGACY_PAIR": TRANSFORM_CONJUGACY_PAIR,
    "TRANSFORM_LEFT_MULT": TRANSFORM_LEFT_MULT,
    "TRANSFORM_DISCRETE_VECTOR": TRANSFORM_DISCRETE_VECTOR,
    "discrete_vector": TRANSFORM_DISCRETE_VECTOR,
    "transition_vector": TRANSFORM_DISCRETE_VECTOR,
    0: TRANSFORM_CONJUGACY_PAIR,
    1: TRANSFORM_LEFT_MULT,
    2: TRANSFORM_DISCRETE_VECTOR,
}

LOSS_MAP = {
    "LOSS_LIE_SOLVABILITY": LOSS_LIE_SOLVABILITY,
    "LOSS_SYMPLECTIC_IDENTITY": LOSS_SYMPLECTIC_IDENTITY,
    "LOSS_INVARIANT_SUBSPACE": LOSS_INVARIANT_SUBSPACE,
    "LOSS_SPECTRAL_DIAGONAL": LOSS_SPECTRAL_DIAGONAL,
    "LOSS_TARGET_MATRIX": LOSS_TARGET_MATRIX,
    "target_matrix": LOSS_TARGET_MATRIX,
    "LOSS_SUBSPACE_CONTAINMENT": LOSS_SUBSPACE_CONTAINMENT,
    "LOSS_PAIRWISE_SYNCHRONIZING": LOSS_PAIRWISE_SYNCHRONIZING,
    "pairwise_synchronizing": LOSS_PAIRWISE_SYNCHRONIZING,
    "quotient_invariant": LOSS_PAIRWISE_SYNCHRONIZING,
    "LOSS_IMAGE_DEFECT": LOSS_IMAGE_DEFECT,
    "image_defect": LOSS_IMAGE_DEFECT,
    "LOSS_DISCRETE_HAMMING": LOSS_DISCRETE_HAMMING,
    "discrete_hamming": LOSS_DISCRETE_HAMMING,
    "hamming": LOSS_DISCRETE_HAMMING,
    0: LOSS_LIE_SOLVABILITY,
    1: LOSS_SYMPLECTIC_IDENTITY,
    2: LOSS_INVARIANT_SUBSPACE,
    3: LOSS_SPECTRAL_DIAGONAL,
    4: LOSS_TARGET_MATRIX,
    5: LOSS_SUBSPACE_CONTAINMENT,
    6: LOSS_PAIRWISE_SYNCHRONIZING,
    7: LOSS_IMAGE_DEFECT,
    8: LOSS_DISCRETE_HAMMING,
}

ALGEBRA_MAP = {
    "ALGEBRA_GROUP": ALGEBRA_GROUP,
    "ALGEBRA_MONOID": ALGEBRA_MONOID,
    "group": ALGEBRA_GROUP,
    "monoid": ALGEBRA_MONOID,
    "semigroup": ALGEBRA_MONOID,
    0: ALGEBRA_GROUP,
    1: ALGEBRA_MONOID,
}

INVERSE_TABLE_SOLVABLE = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13]
INVERSE_TABLE_SYMPLECTIC = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13]


def pad_to_avx2(mat: np.ndarray, target_dim: int = 8) -> np.ndarray:
    """Embed sub-8 matrix into upper-left block with identity padding."""
    cur_dim = mat.shape[0]
    if cur_dim >= target_dim:
        return mat
    padded = np.eye(target_dim, dtype=np.float32)
    padded[:cur_dim, :cur_dim] = mat
    return padded


def build_solvable_isa(dim: int, alpha: float = TORUS_ALPHA) -> list[np.ndarray]:
    """Certified 15-Action SL(d) Solvable / Borel Lie algebra ISA (7-slot paired inverses)."""
    gens = [np.eye(dim, dtype=np.float32) for _ in range(NUM_OPCODES)]
    half_dim = dim // 2
    ea = float(np.exp(alpha))
    e_inv = float(np.exp(-alpha))

    # Slot 1 (OP_1 / OP_2): Transv_{01}^+ and Transv_{01}^-
    gens[1][0, 1] += 1.0
    gens[2][0, 1] -= 1.0

    # Slot 2 (OP_3 / OP_4): Transv_{10}^+ and Transv_{10}^-
    gens[3][1, 0] += 1.0
    gens[4][1, 0] -= 1.0

    # Slot 3 (OP_5 / OP_6): SignedSwap_{01} and SignedSwap_{01}^-1
    gens[5][0, 0] = 0.0
    gens[5][1, 1] = 0.0
    gens[5][0, 1] = 1.0
    gens[5][1, 0] = -1.0

    gens[6][0, 0] = 0.0
    gens[6][1, 1] = 0.0
    gens[6][0, 1] = -1.0
    gens[6][1, 0] = 1.0

    # Slot 4 (OP_7 / OP_8): SignedSwap_{0, d/2} and SignedSwap_{0, d/2}^-1
    gens[7][0, 0] = 0.0
    gens[7][half_dim, half_dim] = 0.0
    gens[7][0, half_dim] = 1.0
    gens[7][half_dim, 0] = -1.0

    gens[8][0, 0] = 0.0
    gens[8][half_dim, half_dim] = 0.0
    gens[8][0, half_dim] = -1.0
    gens[8][half_dim, 0] = 1.0

    # Slot 5 (OP_9 / OP_10): SignedBraid^+ and SignedBraid^-
    gens[9] = np.zeros((dim, dim), dtype=np.float32)
    for k in range(dim - 1):
        gens[9][k + 1, k] = 1.0
    gens[9][0, dim - 1] = -1.0
    gens[10] = gens[9].T.copy()

    # Slot 6 (OP_11 / OP_12): Transv_{12}^+ and Transv_{12}^-
    gens[11][1, 2] += 1.0
    gens[12][1, 2] -= 1.0

    # Slot 7 (OP_13 / OP_14): Cartan^+ and Cartan^-
    gens[13][0, 0] = ea
    gens[13][1, 1] = e_inv

    gens[14][0, 0] = e_inv
    gens[14][1, 1] = ea

    return gens


def build_symplectic_isa(dim: int, alpha: float = TORUS_ALPHA) -> list[np.ndarray]:
    """Certified 15-Action Sp(2n) Symplectic ISA (7-slot paired inverses)."""
    gens = [np.eye(dim, dtype=np.float32) for _ in range(NUM_OPCODES)]
    n = dim // 2
    ea = float(np.exp(alpha))
    e_inv = float(np.exp(-alpha))

    # Slot 1 (OP_1 / OP_2): Coordinate Transvection T_{q0, q1}(+1) and (-1)
    gens[1][0, 1] += 1.0
    gens[1][n + 1, n] -= 1.0

    gens[2][0, 1] -= 1.0
    gens[2][n + 1, n] += 1.0

    # Slot 2 (OP_3 / OP_4): Coordinate Transvection T_{q1, q0}(+1) and (-1)
    gens[3][1, 0] += 1.0
    gens[3][n, n + 1] -= 1.0

    gens[4][1, 0] -= 1.0
    gens[4][n, n + 1] += 1.0

    # Slot 3 (OP_5 / OP_6): Momentum Kick K_0(+1) and (-1)
    gens[5][n, 0] += 1.0
    gens[6][n, 0] -= 1.0

    # Slot 4 (OP_7 / OP_8): Position Shear S_0(+1) and (-1)
    gens[7][0, n] += 1.0
    gens[8][0, n] -= 1.0

    # Slot 5 (OP_9 / OP_10): Symplectic Phase Quarter-Turn J_0 and J_0^-1
    gens[9][0, 0] = 0.0
    gens[9][n, n] = 0.0
    gens[9][n, 0] = 1.0
    gens[9][0, n] = -1.0

    gens[10][0, 0] = 0.0
    gens[10][n, n] = 0.0
    gens[10][n, 0] = -1.0
    gens[10][0, n] = 1.0

    # Slot 6 (OP_11 / OP_12): Cross-Mode Squeezing Transvection S_{0,1}(+1) and (-1)
    gens[11][0, n + 1] += 1.0
    gens[11][1, n] += 1.0

    gens[12][0, n + 1] -= 1.0
    gens[12][1, n] -= 1.0

    # Slot 7 (OP_13 / OP_14): Symplectic Cartan Scaling D_0(e^alpha) and D_0(e^-alpha)
    gens[13][0, 0] = ea
    gens[13][n, n] = e_inv

    gens[14][0, 0] = e_inv
    gens[14][n, n] = ea

    return gens


def compute_idempotent_mask(gens: list, dim: int) -> int:
    """Computes a bitmask where bit k is 1 if generator k is idempotent (G_k^2 == G_k)."""
    mask = 0
    for i in range(1, len(gens)):
        gi = gens[i]
        diff = float(np.max(np.abs(gi @ gi - gi)))
        if diff < 1e-4:
            mask |= 1 << i
    return mask


def validate_algebra(dim: int, gens: list, inv_table: list, algebra_type: int = ALGEBRA_GROUP):
    """Strict mathematical validation of dimension, invertibility, and non-singularity."""
    assert dim in [8, 16, 32, 48, 64] or (2 <= dim <= 128), (
        f"Supported dimensions are [8, 16, 32, 48, 64] (2 <= dim <= 128), got {dim}"
    )
    num_opcodes = len(gens)
    assert len(inv_table) == num_opcodes, (
        f"Expected {num_opcodes} inverse entries, got {len(inv_table)}"
    )

    for i in range(num_opcodes):
        inv_idx = inv_table[i]
        gi = gens[i]
        assert gi.shape == (dim, dim), f"Generator {i} shape mismatch: {gi.shape}"

        if algebra_type == ALGEBRA_GROUP:
            assert 0 <= inv_idx < num_opcodes, f"Invalid inverse index {inv_idx} for op {i}"
            assert inv_table[inv_idx] == i, (
                f"Inverse table is not involutive: inv[{inv_idx}] != {i}"
            )
            det = float(np.linalg.det(gi))
            assert abs(det) > 1e-6, f"Generator {i} is singular (det={det})"
            ginv = gens[inv_idx]
            prod = gi @ ginv
            diff = np.max(np.abs(prod - np.eye(dim, dtype=np.float32)))
            assert diff < 1e-4, f"Generator {i} * inv({inv_idx}) != Identity (max diff: {diff})"
        else:
            # ALGEBRA_MONOID
            assert inv_idx == NO_INVERSE or (0 <= inv_idx < num_opcodes), (
                f"Invalid inverse index {inv_idx} for op {i} in monoid"
            )
            if inv_idx != NO_INVERSE:
                ginv = gens[inv_idx]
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
    base_norm: float,
    is_instance: int = 1,
    algebra_type: int = ALGEBRA_GROUP,
    target_rank: int = 0,
    idempotent_mask: int = 0,
) -> bytes:
    """Serializes problem into 64-byte aligned ABI buffer (18,496 bytes for K=15)."""
    validate_algebra(dim, gens, inv_table, algebra_type=algebra_type)
    num_opcodes = len(gens)

    if idempotent_mask == 0:
        idempotent_mask = compute_idempotent_mask(gens, dim)

    header = struct.pack(
        "<I10BH",
        problem_id,
        dim,
        transform_type,
        loss_mode,
        max_steps,
        num_opcodes,
        benchmark_id,
        is_instance,
        algebra_type,
        target_rank,
        0,
        idempotent_mask,
    )

    inv_table_clean = [
        NO_INVERSE if (x is None or x == -1 or x == NO_INVERSE) else int(x) for x in inv_table
    ]
    inv_pad_len = (16 - (num_opcodes % 16)) % 16
    inv_bytes = bytes(inv_table_clean) + b"\x00" * inv_pad_len

    sa_padded = np.zeros(MAX_COEFFS, dtype=np.float32)
    sa_padded[: dim * dim] = state_a.flatten()

    sb_padded = np.zeros(MAX_COEFFS, dtype=np.float32)
    sb_padded[: dim * dim] = state_b.flatten()

    tm_padded = np.zeros(MAX_COEFFS, dtype=np.float32)
    tm_padded[: dim * dim] = target_mask.flatten()

    gen_list = []
    for g in gens:
        gp = np.zeros(MAX_COEFFS, dtype=np.float32)
        gp[: dim * dim] = g.flatten()
        gen_list.append(gp.tobytes())
    gen_bytes = b"".join(gen_list)

    curr_len = (
        len(header)
        + len(inv_bytes)
        + len(sa_padded) * 4
        + len(sb_padded) * 4
        + len(tm_padded) * 4
        + len(gen_bytes)
        + 4
    )
    final_pad_len = (64 - (curr_len % 64)) % 64
    norm_and_pad = struct.pack("<f", base_norm) + b"\x00" * final_pad_len

    buf = (
        header
        + inv_bytes
        + sa_padded.tobytes()
        + sb_padded.tobytes()
        + tm_padded.tobytes()
        + gen_bytes
        + norm_and_pad
    )

    if num_opcodes == 15:
        assert len(buf) == 18496, f"Expected 18,496 bytes for 15 opcodes, got {len(buf)}"
    assert len(buf) % 64 == 0, f"Expected 64-byte aligned buffer, got {len(buf)}"
    return buf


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
    is_instance: int = 1,
    algebra_type: int = ALGEBRA_GROUP,
    target_rank: int = 0,
    idempotent_mask: int = 0,
    var_name: str = "GLOBAL_PROBLEM",
) -> str:
    """Generates copy-pasteable static C struct definition."""
    num_opcodes = len(gens)
    if idempotent_mask == 0:
        idempotent_mask = compute_idempotent_mask(gens, dim)

    inv_table_clean = [
        NO_INVERSE if (x is None or x == -1 or x == NO_INVERSE) else int(x) for x in inv_table
    ]

    def fmt_array(arr, indent=8):
        lines = []
        flat = arr.flatten().tolist()
        sp = " " * indent
        for i in range(0, len(flat), 8):
            chunk = ", ".join(f"{x:12.7f}f" for x in flat[i : i + 8])
            lines.append(f"{sp}{chunk},")
        return "\n".join(lines)

    lines = [
        "// Auto-generated by Serrex Problem Compiler",
        '#include "serrex.h"',
        "",
        f"static const ProblemDescriptor {var_name} = {{",
        f"    .problem_id = {problem_id},",
        f"    .active_dim = {dim},",
        f"    .transform_type = {transform_type},",
        f"    .loss_mode = {loss_mode},",
        f"    .max_steps = {max_steps},",
        f"    .num_opcodes = {num_opcodes},",
        f"    .benchmark_id = {benchmark_id},",
        f"    .is_instance = {is_instance},",
        f"    .algebra_type = {algebra_type},",
        f"    .target_rank = {target_rank},",
        "    .reserved0 = 0,",
        f"    .idempotent_mask = {idempotent_mask},",
        f"    .inverse_table = {{{', '.join(str(x) for x in inv_table_clean)}}},",
        "    .pad0 = 0,",
        "    .state_a = {",
    ]

    sa_p = np.zeros(MAX_COEFFS, dtype=np.float32)
    sa_p[: dim * dim] = state_a.flatten()
    lines.append(fmt_array(sa_p))
    lines.append("    },")

    lines.append("    .state_b = {")
    sb_p = np.zeros(MAX_COEFFS, dtype=np.float32)
    sb_p[: dim * dim] = state_b.flatten()
    lines.append(fmt_array(sb_p))
    lines.append("    },")

    lines.append("    .target_mask = {")
    tm_p = np.zeros(MAX_COEFFS, dtype=np.float32)
    tm_p[: dim * dim] = target_mask.flatten()
    lines.append(fmt_array(tm_p))
    lines.append("    },")

    lines.append("    .generators = {")
    for op in range(num_opcodes):
        g_p = np.zeros(MAX_COEFFS, dtype=np.float32)
        g_p[: dim * dim] = gens[op].flatten()
        lines.append(f"        // OP_{op}")
        lines.append(fmt_array(g_p))
        if op < num_opcodes - 1:
            lines.append("        ,")
    lines.append("    },")

    lines.append(f"    .base_norm = {base_norm:.7f}f,")
    lines.append("    .pad1 = {0}")
    lines.append("};")

    return "\n".join(lines)


def compile_spec(spec_data: dict, default_dim: int = 8, default_max_steps: int = 64):
    """Parses JSON specification into validated problem matrices."""
    raw_dim = int(spec_data.get("active_dim", default_dim))
    tt_str = spec_data.get("transform_type", "TRANSFORM_CONJUGACY_PAIR")
    transform_type = TRANSFORM_MAP.get(tt_str, TRANSFORM_CONJUGACY_PAIR)

    if transform_type == TRANSFORM_DISCRETE_VECTOR:
        dim = raw_dim
    elif raw_dim <= 8:
        dim = 8
    elif raw_dim <= 16:
        dim = 16
    else:
        dim = raw_dim

    problem_id = int(spec_data.get("problem_id", 1))
    benchmark_id = int(spec_data.get("benchmark_id", 0))
    max_steps_raw = int(spec_data.get("max_steps", default_max_steps))
    max_steps = min(max_steps_raw, 255) if dim <= 16 else max_steps_raw
    name = spec_data.get("name", "custom_problem")

    lm_str = spec_data.get("loss_mode", "LOSS_LIE_SOLVABILITY")
    loss_mode = LOSS_MAP.get(lm_str, LOSS_LIE_SOLVABILITY)

    alg_str = spec_data.get("algebra_type", "ALGEBRA_GROUP")
    algebra_type = ALGEBRA_MAP.get(alg_str, ALGEBRA_GROUP)

    if "canonical_a" in spec_data:
        a_raw = np.array(spec_data["canonical_a"], dtype=np.float32)
    elif "canonical_vector" in spec_data:
        a_raw = np.zeros((raw_dim, raw_dim), dtype=np.float32)
        for x, dst in enumerate(spec_data["canonical_vector"]):
            a_raw[int(dst), x] = 1.0
    else:
        a_raw = np.eye(raw_dim, dtype=np.float32)

    b_raw = np.array(spec_data.get("canonical_b", np.eye(raw_dim)), dtype=np.float32)

    if "target_mask" in spec_data:
        tm_raw = np.array(spec_data["target_mask"], dtype=np.float32)
    elif "target_vector" in spec_data:
        tm_raw = np.zeros((raw_dim, raw_dim), dtype=np.float32)
        for x, dst in enumerate(spec_data["target_vector"]):
            tm_raw[int(dst), x] = 1.0
    else:
        tm_raw = np.eye(raw_dim, dtype=np.float32)

    state_a = pad_to_avx2(a_raw, dim)
    state_b = pad_to_avx2(b_raw, dim)
    target_mask = pad_to_avx2(tm_raw, dim)

    gens_raw = spec_data.get("generators", None)
    if gens_raw:
        gens = [pad_to_avx2(np.array(g, dtype=np.float32), dim) for g in gens_raw]
    elif "generator_vectors" in spec_data:
        gens = []
        for g_vec in spec_data["generator_vectors"]:
            m = np.zeros((raw_dim, raw_dim), dtype=np.float32)
            for x, dst in enumerate(g_vec):
                m[int(dst), x] = 1.0
            gens.append(pad_to_avx2(m, dim))
    else:
        gens = (
            build_solvable_isa(dim)
            if transform_type == TRANSFORM_CONJUGACY_PAIR
            else build_symplectic_isa(dim)
        )

    if "inverse_table" in spec_data:
        raw_inv = spec_data["inverse_table"]
        inv_table = [
            NO_INVERSE if (x is None or x == -1 or x == NO_INVERSE) else int(x) for x in raw_inv
        ]
    elif algebra_type == ALGEBRA_MONOID or "generators" in spec_data:
        inv_table = []
        for i in range(len(gens)):
            gi = gens[i]
            matched_inv = NO_INVERSE
            try:
                if abs(float(np.linalg.det(gi))) > 1e-5:
                    for j in range(len(gens)):
                        diff = np.max(np.abs(gi @ gens[j] - np.eye(dim, dtype=np.float32)))
                        if diff < 1e-4:
                            matched_inv = j
                            break
            except Exception:
                pass
            inv_table.append(matched_inv)
    else:
        inv_table = (
            INVERSE_TABLE_SOLVABLE
            if transform_type == TRANSFORM_CONJUGACY_PAIR
            else INVERSE_TABLE_SYMPLECTIC
        )

    if "idempotent_mask" in spec_data and spec_data["idempotent_mask"] is not None:
        idempotent_mask = int(spec_data["idempotent_mask"])
    else:
        idempotent_mask = compute_idempotent_mask(gens, dim)

    if "target_rank" in spec_data and spec_data["target_rank"] is not None:
        target_rank = int(spec_data["target_rank"])
    elif loss_mode in [LOSS_TARGET_MATRIX, LOSS_SUBSPACE_CONTAINMENT]:
        target_rank = int(np.linalg.matrix_rank(target_mask))
    else:
        target_rank = 0

    base_norm = float(np.sum(state_a * state_a) + np.sum(state_b * state_b))
    if base_norm < 1e-4:
        base_norm = float(dim)

    is_instance = int(spec_data.get("is_instance", 1 if "canonical_a" in spec_data else 0))

    return (
        problem_id,
        dim,
        transform_type,
        loss_mode,
        max_steps,
        benchmark_id,
        inv_table,
        state_a,
        state_b,
        target_mask,
        gens,
        base_norm,
        is_instance,
        name,
        algebra_type,
        target_rank,
        idempotent_mask,
    )


def compile_problem_spec(
    spec_input: str | Path | dict[str, Any],
    build_dir: str | Path = "build",
    out_bin: str | Path | None = None,
    out_c: str | Path | None = None,
) -> dict[str, Any]:
    """
    Compiles a problem specification into .bin (in build/problems) and .c (in build/gen) artifacts.

    Args:
        spec_input: Path to JSON specification file, or dict containing the specification.
        build_dir: Base directory where artifacts will be written (default: 'build').
        out_bin: Optional explicit path for the generated .bin file.
        out_c: Optional explicit path for the generated .c file.

    Returns:
        dict containing compiled problem metadata.
    """
    spec_data = load_json_spec(spec_input)

    build_path = Path(build_dir)
    prob_dir = build_path if build_path.name == "problems" else (build_path / "problems")
    gen_dir = build_path if build_path.name == "gen" else (build_path / "gen")
    prob_dir.mkdir(parents=True, exist_ok=True)
    gen_dir.mkdir(parents=True, exist_ok=True)

    prob = compile_spec(spec_data)
    (
        problem_id,
        dim,
        transform_type,
        loss_mode,
        max_steps,
        benchmark_id,
        inv_table,
        state_a,
        state_b,
        target_mask,
        gens,
        base_norm,
        is_instance,
        name,
        algebra_type,
        target_rank,
        idempotent_mask,
    ) = prob

    if dim <= 16:
        if out_bin is not None:
            bin_path = Path(out_bin)
            bin_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            bin_path = prob_dir / f"{name}.bin"

        if out_c is not None:
            c_path = Path(out_c)
            c_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            c_path = gen_dir / f"{name}.c"

        bin_bytes = serialize_problem(
            problem_id,
            dim,
            transform_type,
            loss_mode,
            max_steps,
            benchmark_id,
            inv_table,
            state_a,
            state_b,
            target_mask,
            gens,
            base_norm,
            is_instance=is_instance,
            algebra_type=algebra_type,
            target_rank=target_rank,
            idempotent_mask=idempotent_mask,
        )

        with open(bin_path, "wb") as f:
            f.write(bin_bytes)

        # If input is a file path and its stem differs from spec name, write an alias copy
        if isinstance(spec_input, (str, Path)) and out_bin is None:
            stem = Path(spec_input).stem
            alias_bin = prob_dir / f"{stem}.bin"
            if alias_bin != bin_path:
                with open(alias_bin, "wb") as f:
                    f.write(bin_bytes)

        c_code = export_to_c(
            problem_id,
            dim,
            transform_type,
            loss_mode,
            max_steps,
            benchmark_id,
            inv_table,
            state_a,
            state_b,
            target_mask,
            gens,
            base_norm,
            is_instance=is_instance,
            algebra_type=algebra_type,
            target_rank=target_rank,
            idempotent_mask=idempotent_mask,
        )

        with open(c_path, "w") as f:
            f.write(c_code)

        if isinstance(spec_input, (str, Path)) and out_c is None:
            stem = Path(spec_input).stem
            alias_c = gen_dir / f"{stem}.c"
            if alias_c != c_path:
                with open(alias_c, "w") as f:
                    f.write(c_code)

        str_bin = str(bin_path)
        str_c = str(c_path)
        size_bytes = len(bin_bytes)
    else:
        # GPU problem (d > 16, e.g. d=64)
        validate_algebra(dim, gens, inv_table, algebra_type=algebra_type)
        str_bin = ""
        str_c = ""
        size_bytes = 0

    res = {
        "problem_id": problem_id,
        "name": name,
        "active_dim": dim,
        "bin_path": str_bin,
        "c_path": str_c,
        "transform_type": transform_type,
        "loss_mode": loss_mode,
        "max_steps": max_steps,
        "benchmark_id": benchmark_id,
        "base_norm": base_norm,
        "is_instance": is_instance,
        "inverse_table": inv_table,
        "algebra_type": algebra_type,
        "target_rank": target_rank,
        "idempotent_mask": idempotent_mask,
        "canonical_a": state_a.tolist(),
        "canonical_b": state_b.tolist(),
        "target_mask": target_mask.tolist(),
        "generators": [g.tolist() for g in gens],
        "num_opcodes": len(gens),
        "size_bytes": size_bytes,
        "semantic_dictionary": spec_data.get("semantic_dictionary", {}),
    }

    # Preserve any additional domain-specific keys from original spec_data
    for k, v in spec_data.items():
        if k not in res:
            res[k] = v

    return res
