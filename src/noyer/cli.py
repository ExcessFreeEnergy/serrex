"""
Noyer Unified CLI Entrypoint:
Provides the single-command solving pipeline:
    noyer solve <path/to/problem.json> [options]
Ingests problem specification, generates C struct, compiles .bin into build/problems/,
runs high-speed PPO solver with authentic PufferLib TUI, and certifies the proof.
"""

import argparse
import os
import sys
from pathlib import Path
from rich.console import Console

from noyer.compiler import compile_problem_spec
from noyer.solver import solve_instance


console = Console()


def solve_command(args):
    spec_path = Path(args.problem_spec)
    if not spec_path.exists():
        console.print(f"[bold red]Error:[/bold red] Problem specification '{spec_path}' does not exist.")
        sys.exit(1)

    build_dir = Path(args.build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold cyan]Noyer One-Command Problem Solver[/bold cyan]: [white]{spec_path}[/white]")
    console.print(f"[1/3] Ingesting and compiling specification into '{build_dir}'...")

    meta = compile_problem_spec(spec_path, build_dir=build_dir)
    bin_path = meta["bin_path"]
    c_path = meta["c_path"]
    name = meta["name"]
    dim = meta["active_dim"]

    console.print(f"      Compiled [bold green]{name}[/bold green] (Dim {dim}, Mode {meta['loss_mode']})")
    console.print(f"      Generated binary: [magenta]{bin_path}[/magenta] ({meta['size_bytes']} bytes)")
    console.print(f"      Generated C struct: [magenta]{c_path}[/magenta]")

    cert_out = args.out or str(build_dir / f"{name}_certificate.json")

    console.print(f"[2/3] Launching vectorized RL solver ({args.envs} parallel C environments, Arch: {args.arch})...")
    report = solve_instance(
        bin_path=bin_path,
        spec_data=meta,
        total_timesteps=args.timesteps,
        num_envs=args.envs,
        horizon=args.horizon,
        num_threads=args.threads,
        arch=args.arch,
        depth=args.depth,
        hidden_dim=args.hidden_dim,
        enable_archive=not args.no_archive,
        archive_reset_prob=args.archive_reset_prob,
        stagnation_patience=args.stagnation_patience,
        enable_counterexample=not args.no_counterexample,
        device_str=args.device,
        quiet=args.quiet,
        certificate_out=cert_out
    )

    console.print(f"[3/3] Mathematical verification complete.")
    console.print(f"      Certificate saved to: [bold cyan]{cert_out}[/bold cyan]")

    if report.get("solved"):
        console.print("[bold green]Success: Mathematical Certificate Verified down to Machine Precision![/bold green]")
        sys.exit(0)
    elif report.get("refuted"):
        console.print("[bold green]Success: Counterexample & Invariant Obstruction Mathematically Certified![/bold green]")
        sys.exit(0)
    else:
        console.print("[bold yellow]Completed: Step budget exhausted before finding certificate or obstruction.[/bold yellow]")
        sys.exit(1)


def compile_command(args):
    spec_path = Path(args.problem_spec)
    if not spec_path.exists():
        console.print(f"[bold red]Error:[/bold red] Problem specification '{spec_path}' does not exist.")
        sys.exit(1)

    build_dir = Path(args.build_dir)
    meta = compile_problem_spec(spec_path, build_dir=build_dir)
    console.print(f"[bold green]Successfully compiled '{meta['name']}' to {meta['bin_path']}[/bold green]")


def main():
    parser = argparse.ArgumentParser(
        description="Noyer: Mathematical Problem Solver & Lie Group Untangling Engine"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # solve subcommand
    solve_parser = subparsers.add_parser("solve", help="One-shot compile and solve a mathematical problem")
    solve_parser.add_argument("problem_spec", type=str, help="Path to JSON problem specification")
    solve_parser.add_argument("--timesteps", type=int, default=10_000_000, help="Total step budget (default 10,000,000)")
    solve_parser.add_argument("--envs", type=int, default=1024, help="Number of parallel environments (default 1024)")
    solve_parser.add_argument("--horizon", type=int, default=32, help="Rollout horizon length (default 32)")
    solve_parser.add_argument("--threads", type=int, default=16, help="OpenMP threads (default 16)")
    solve_parser.add_argument("--arch", type=str, default="resnet", choices=["resnet", "mlp"], help="Policy network architecture")
    solve_parser.add_argument("--depth", type=int, default=8, help="Number of residual blocks for ResNet (default 8)")
    solve_parser.add_argument("--hidden-dim", type=int, default=128, help="Hidden dimension (default 128)")
    solve_parser.add_argument("--no-archive", action="store_true", help="Disable Go-Explore stepping-stone archive")
    solve_parser.add_argument("--archive-reset-prob", type=float, default=0.80, help="Stepping-stone reset probability (default 0.80)")
    solve_parser.add_argument("--stagnation-patience", type=int, default=8, help="Number of dual stagnation epochs before checking attractor (default 8)")
    solve_parser.add_argument("--no-counterexample", action="store_true", help="Disable automatic counterexample certification mode")
    solve_parser.add_argument("--device", type=str, default=None, help="'cuda', 'cpu', or None (auto)")
    solve_parser.add_argument("--quiet", action="store_true", help="Disable live TUI dashboard")
    solve_parser.add_argument("--build-dir", type=str, default="build/problems", help="Build directory for .bin artifacts")
    solve_parser.add_argument("--out", type=str, default=None, help="Output certificate report JSON path")

    # compile subcommand
    compile_parser = subparsers.add_parser("compile", help="Compile JSON problem specification into .bin and .c artifacts")
    compile_parser.add_argument("problem_spec", type=str, help="Path to JSON problem specification")
    compile_parser.add_argument("--build-dir", type=str, default="build/problems", help="Build directory for .bin artifacts")

    # Support shorthand: noyer <problem.json> -> defaults to solve
    if len(sys.argv) > 1 and sys.argv[1] not in ["solve", "compile", "-h", "--help"]:
        # Prepend 'solve'
        sys.argv.insert(1, "solve")

    args = parser.parse_args()

    if args.command == "solve":
        solve_command(args)
    elif args.command == "compile":
        compile_command(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
