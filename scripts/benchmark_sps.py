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


def run_benchmark(benchmark_id: int = 0, dim: int = 8, num_threads: int = 16):
    bin_path = os.path.join(os.path.dirname(__file__), "..", "bin", "bench_sps")
    if not os.path.exists(bin_path):
        console.print("[yellow]Building bench_sps binary...[/yellow]")
        subprocess.run(["make", "bin/bench_sps"], check=True)

    bench_name = "Lie Solvability SL(d)" if benchmark_id == 0 else "Symplectic Sp(2n)"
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
    parser.add_argument("--dim", type=int, default=8, help="Matrix dimension")
    parser.add_argument("--threads", type=int, default=16, help="OpenMP threads")
    args = parser.parse_args()

    run_benchmark(args.benchmark, args.dim, args.threads)


if __name__ == "__main__":
    main()
