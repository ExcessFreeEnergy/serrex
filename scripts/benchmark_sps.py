#!/usr/bin/env python3
"""
Noyer SPS Benchmark (Python / uv)
Measures multi-environment throughput across 4,096 parallel C environment instances.
"""

import os
import sys
import time
import subprocess
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()


def run_benchmark(benchmark_id: int = 1, dim: int = 16, num_threads: int = 16):
    bin_name = "bench_sps_16" if dim > 8 else "bench_sps"
    bin_path = os.path.join(os.path.dirname(__file__), "..", "bin", bin_name)
    if not os.path.exists(bin_path):
        console.print(f"[yellow]Building {bin_name} binary...[/yellow]")
        subprocess.run(["make", f"bin/{bin_name}"], check=True)

    if benchmark_id == 0:
        bench_name = f"Lie Solvability SL({dim}, R)"
    elif dim == 16:
        bench_name = "Symplectic Sp(16, R) [Flagship]"
    else:
        bench_name = f"Symplectic Sp({dim}, R)"

    console.print(Panel.fit(
        f"[bold cyan]PROJECT NOYER: 4,096-Parallel Vector Environment SPS Benchmark[/bold cyan]\n"
        f"Benchmark: [bold yellow]{bench_name}[/bold yellow] | Dim: [bold green]{dim}[/bold green] | Threads: [bold magenta]{num_threads}[/bold magenta]",
        border_style="cyan"
    ))

    cmd = [bin_path, str(benchmark_id), str(dim), str(num_threads)]
    start = time.time()
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    duration = time.time() - start

    if res.returncode != 0:
        console.print(f"[bold red]Benchmark failed:[/bold red]\n{res.stderr}")
        sys.exit(1)

    lines = res.stdout.strip().split("\n")
    sps_line = [l for l in lines if "Throughput" in l]
    time_line = [l for l in lines if "Elapsed Time" in l]
    steps_line = [l for l in lines if "Total Steps" in l]

    table = Table(title="Throughput Summary", border_style="green")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white")

    if time_line:
        table.add_row("Elapsed Time", time_line[0].split(":")[-1].strip())
    if steps_line:
        table.add_row("Total Steps Executed", steps_line[0].split(":")[-1].strip())
    if sps_line:
        table.add_row("Throughput (SPS)", sps_line[0].split(":")[-1].strip())

    console.print(table)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Noyer High-Throughput SPS Benchmark")
    parser.add_argument("--benchmark", type=int, default=1, choices=[0, 1], help="0: Solvability, 1: Symplectic")
    parser.add_argument("--dim", type=int, default=16, choices=[8, 16], help="Matrix dimension (8 or 16)")
    parser.add_argument("--threads", type=int, default=16, help="OpenMP threads")
    args = parser.parse_args()

    run_benchmark(args.benchmark, args.dim, args.threads)


if __name__ == "__main__":
    main()
