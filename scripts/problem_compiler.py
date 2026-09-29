#!/usr/bin/env python3
"""
Noyer Problem Compiler CLI Helper:
Compiles JSON problem specifications into 64-byte aligned binary ProblemDescriptor
files (18,496 bytes) and static C structs via noyer.compiler.
"""

import argparse
import sys
from pathlib import Path

# Ensure src/ is on sys.path
src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from noyer.compiler import compile_problem_spec, strip_json_comments  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Noyer Universal Problem Compiler")
    parser.add_argument(
        "--spec", type=str, required=True, help="JSON specification file path, or '-' for stdin"
    )
    parser.add_argument("--out", type=str, default=None, help="Output .bin file path")
    parser.add_argument("--export-c", type=str, default=None, help="Export static C struct to file")
    parser.add_argument(
        "--build-dir", type=str, default="build/problems", help="Build directory for artifacts"
    )

    args = parser.parse_args()

    if args.spec == "-":
        content = sys.stdin.read()
        import json

        spec_data = json.loads(strip_json_comments(content))
        spec_input = spec_data
    else:
        spec_input = args.spec

    meta = compile_problem_spec(
        spec_input, build_dir=args.build_dir, out_bin=args.out, out_c=args.export_c
    )

    print(
        f"[Compiler] Compiled '{meta['name']}' "
        f"(Dim {meta['active_dim']}, Mode {meta['loss_mode']}) "
        f"to {meta['bin_path']} ({meta['size_bytes']} bytes)."
    )
    if args.export_c:
        print(f"[Compiler] Exported C struct to {meta['c_path']}")


if __name__ == "__main__":
    main()
