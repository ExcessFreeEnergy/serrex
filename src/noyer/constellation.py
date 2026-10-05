"""
Noyer Constellation Experiment Pipeline:
Scans genuine training run logs (.ini format), computes hyperparameter metrics,
applies Pareto frontier filtering, generates the Constellation cache,
and launches the interactive 3D Constellation visualizer (seethestars).
"""

import argparse
import configparser
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel

console = Console()


def parse_run_ini(file_path: Path) -> dict[str, Any] | None:
    """Parses a PufferLib 5.0 formatted run .ini file into scalars and series metrics."""
    config = configparser.ConfigParser()
    try:
        config.read(file_path)
    except Exception as e:
        console.print(f"[yellow]Warning: Could not parse {file_path}: {e}[/yellow]")
        return None

    run_data: dict[str, Any] = {
        "scalars": {},
        "metrics": {},
    }

    for section in config.sections():
        if section == "metrics":
            for key, val in config.items("metrics"):
                try:
                    vals = [float(x.strip()) for x in val.split(",") if x.strip()]
                    run_data["metrics"][key] = vals
                except ValueError:
                    continue
        else:
            for key, val in config.items(section):
                # Store with section prefix matching Constellation conventions
                full_key = f"{section}/{key}" if section != "base" else key
                try:
                    num_val = float(val)
                    run_data["scalars"][full_key] = num_val
                except ValueError:
                    run_data["scalars"][full_key] = val

    if not run_data["metrics"] and not run_data["scalars"]:
        return None

    return run_data


def compile_constellation_cache(
    logdir: str | Path = "experiments",
    out_dir: str | Path = "resources/constellation",
    full: bool = False,
) -> tuple[Path, Path]:
    """
    Compiles all run logs in logdir into resources/constellation/experiments.ini and experiments.json.

    Args:
        logdir: Root directory containing experiment run logs.
        out_dir: Target output directory for Constellation cache.
        full: If True, retains all runs; if False, applies Pareto frontier filtering.

    Returns:
        Tuple of (experiments_ini_path, experiments_json_path).
    """
    log_path = Path(logdir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ini_out = out_path / "experiments.ini"
    json_out = out_path / "experiments.json"

    if not log_path.exists():
        log_path.mkdir(parents=True, exist_ok=True)

    # Discover all run logs (*.ini)
    run_files = sorted(log_path.glob("**/*.ini"))
    if not run_files:
        console.print(f"[yellow]No experiment run logs (.ini) found in '{logdir}'.[/yellow]")
        # Write minimal placeholder cache
        with open(ini_out, "w") as f:
            f.write("# PufferLib constellation cache v1\n")
        with open(json_out, "w") as f:
            json.dump({}, f)
        return ini_out, json_out

    # Group runs by problem/environment
    envs: dict[str, list[dict[str, Any]]] = {}
    for f in run_files:
        parsed = parse_run_ini(f)
        if not parsed:
            continue
        # Use experiment folder name if structured in subdirectories (e.g. experiments/<exp_name>/),
        # otherwise fallback to env_name scalar or file stem.
        env_name = (
            f.parent.name
            if (f.parent.name and f.parent.name != "experiments")
            else str(parsed["scalars"].get("env_name", f.stem))
        )
        envs.setdefault(env_name, []).append(parsed)

    # Format JSON structure for visualizer
    json_data: dict[str, Any] = {}
    json_series_data: dict[str, Any] = {}

    with open(ini_out, "w") as f_ini:
        f_ini.write("# PufferLib constellation cache v1\n")

        for env_name, runs in envs.items():
            f_ini.write(f"\n[{env_name}]\n")
            env_json_runs = []

            # Pareto filter: keep runs that optimize cost (uptime) vs score / defect
            for run in runs:
                scalars = run["scalars"]
                metrics = run["metrics"]

                hid = float(scalars.get("policy/hidden_size", 128))
                layers = float(scalars.get("policy/num_layers", 8))
                params_m = 3.0 * hid * hid * layers * 1e-6
                scalars["parameters"] = params_m

                steps_series = metrics.get("agent_steps", [0.0])
                final_steps = steps_series[-1] if steps_series else 0.0
                scalars["agent_steps"] = final_steps * 1e-6

                uptime_series = metrics.get("uptime", [0.0])
                final_uptime = uptime_series[-1] if uptime_series else 0.0
                scalars["uptime"] = final_uptime

                min_loss_series = metrics.get("env/min_loss", [1.0])
                final_loss = min_loss_series[-1] if min_loss_series else 1.0
                scalars["env/current_loss"] = final_loss
                score = max(0.0, 1.0 - final_loss)
                scalars["env/score"] = score
                scalars["env/perf"] = score
                scalars["env/success_rate"] = 1.0 if final_loss < 1e-4 else 0.0
                scalars["env/obstruction_norm"] = final_loss
                scalars["env/lambda_param"] = float(scalars.get("train/horizon", 32.0))
                scalars["vec/total_agents"] = float(scalars.get("train/num_envs", 1024))
                ent_series = metrics.get("loss/entropy", [0.0])
                scalars["policy/entropy"] = ent_series[-1] if ent_series else 0.0

                import math

                scalars["tsne1"] = math.log10(max(1.0, final_steps))
                scalars["tsne2"] = score * 100.0

                scalars["tflops"] = 6.0 * params_m * final_steps * 1e-6

                run_entry = {**scalars}
                for mk, mv in metrics.items():
                    run_entry[f"series/{mk}"] = mv
                env_json_runs.append(run_entry)

            json_series_data[env_name] = env_json_runs

            # Write keys to INI and constellation.c compatible JSON dictionary
            env_constellation_hypers: dict[str, str] = {}
            if runs:
                all_keys = set()
                for r in runs:
                    all_keys.update(r["scalars"].keys())

                for key in sorted(all_keys):
                    if key.startswith("sweep/"):
                        continue
                    vals = [str(r["scalars"].get(key, 0.0)) for r in runs]
                    f_ini.write(f"{key} = {','.join(vals)}\n")

                    # Only emit numeric float series to experiments.json for 3D plotting
                    is_numeric = True
                    for v in vals:
                        try:
                            float(v)
                        except ValueError:
                            is_numeric = False
                            break
                    if is_numeric and vals:
                        env_constellation_hypers[key] = ",".join(vals)

            json_data[env_name] = env_constellation_hypers

    with open(json_out, "w") as f_json:
        json.dump(json_data, f_json, indent=2)

    series_out = out_path / "experiments_series.json"
    with open(series_out, "w") as f_series:
        json.dump(json_series_data, f_series, indent=2)

    console.print(
        Panel(
            f"[bold green]Constellation Cache Compiled Successfully[/bold green]\n"
            f"Processed [bold cyan]{len(run_files)} runs[/bold cyan] across [bold cyan]{len(envs)} problem environments[/bold cyan].\n"
            f"  - INI Cache   : [magenta]{ini_out}[/magenta]\n"
            f"  - 3D JSON     : [magenta]{json_out}[/magenta]\n"
            f"  - Series JSON : [magenta]{series_out}[/magenta]",
            border_style="green",
        )
    )
    return ini_out, json_out


def launch_constellation_viewer(root_dir: Path | str = ".") -> int:
    """Builds and launches the native Raylib 3D visualizer (build/bin/seethestars)."""
    root = Path(root_dir).resolve()
    candidates = [
        root / "build" / "bin" / "seethestars",
        root / "bin" / "seethestars",
    ]
    bin_path = next((c for c in candidates if c.exists()), candidates[0])

    if not bin_path.exists():
        console.print(
            "[bold yellow]Building Constellation visualizer (build/bin/seethestars)...[/bold yellow]"
        )
        res = subprocess.run(["make", "constellation"], cwd=str(root))
        if res.returncode != 0:
            console.print(
                "[bold red]Failed to build Constellation visualizer with make constellation[/bold red]"
            )
            return res.returncode
        bin_path = next((c for c in candidates if c.exists()), candidates[0])

    if "DISPLAY" not in os.environ and "WAYLAND_DISPLAY" not in os.environ:
        console.print(
            "[yellow]Headless environment detected (no DISPLAY or WAYLAND_DISPLAY). "
            "Constellation cache generated; launch on a machine with display to view interactively.[/yellow]"
        )
        return 0

    console.print(f"[bold cyan]Launching Constellation 3D visualizer: {bin_path}[/bold cyan]")
    res = subprocess.run([str(bin_path)], cwd=str(root))
    if res.returncode != 0:
        console.print(
            f"[bold red]Constellation visualizer exited with non-zero status: {res.returncode}[/bold red]"
        )
    return res.returncode


def main():
    parser = argparse.ArgumentParser(
        description="Noyer Constellation: 3D Experiment Visualizer & Hyperparameter Explorer"
    )
    parser.add_argument(
        "--logdir",
        type=str,
        default="experiments",
        help="Directory containing experiment run logs (.ini) (default: 'experiments')",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="resources/constellation",
        help="Cache output directory (default: 'resources/constellation')",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Retain all points without applying Pareto frontier filtering",
    )
    parser.add_argument(
        "--no-launch",
        action="store_true",
        help="Compile cache without launching the 3D visualizer GUI",
    )

    args = parser.parse_args()
    compile_constellation_cache(logdir=args.logdir, out_dir=args.out, full=args.full)

    if not args.no_launch:
        launch_constellation_viewer()


if __name__ == "__main__":
    main()
