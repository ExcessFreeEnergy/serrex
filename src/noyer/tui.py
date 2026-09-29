"""
Noyer PufferLib-Style Rich Terminal UI Dashboard:
Provides the authentic PufferLib 4.0 TUI dashboard with live hardware monitoring,
SPS throughput, loss minimization metrics, and win detection telemetry.
"""

import os
import sys
import time
from typing import Dict, Any, Optional
import rich
from rich.table import Table
from rich.console import Console
from rich import box


def abbreviate(num: float, b2: str = "[bright_white]", c2: str = "[white]") -> str:
    """Formats large numbers into compact K/M/B/T strings."""
    prefixes = ["", "K", "M", "B", "T"]
    for prefix in prefixes:
        if num < 1e3 or prefix == "T":
            break
        num /= 1e3
    return f"{b2}{num:.1f}{c2}{prefix}"


def format_duration(seconds: float, b2: str = "[bright_white]", c2: str = "[white]") -> str:
    """Formats seconds into readable human duration."""
    if seconds < 0:
        return f"{b2}0{c2}s"
    if seconds < 1:
        return f"{b2}{seconds * 1000:.0f}{c2}ms"
    seconds = int(seconds)
    d = f"{b2}{seconds // 86400}{c2}d " if seconds >= 86400 else ""
    h = f"{b2}{(seconds // 3600) % 24}{c2}h " if seconds >= 3600 else ""
    m = f"{b2}{(seconds // 60) % 60}{c2}m " if seconds >= 60 else ""
    s = f"{b2}{seconds % 60}{c2}s"
    return f"{d}{h}{m}{s}".strip()


def format_perf(name: str, color: str, delta_ref: float, elapsed: float, b2: str = "[bright_white]", c2: str = "[white]") -> tuple:
    percent = 0 if delta_ref == 0 else int(100 * elapsed / delta_ref - 1e-5)
    return f"{color}{name}", format_duration(elapsed, b2, c2), f"{b2}{percent:2d}{c2}%"


class PufferDashboard:
    """Authentic PufferLib 4.0 TUI Terminal Dashboard."""

    def __init__(self, env_name: str, total_timesteps: int, model_params: int = 32000):
        self.env_name = env_name
        self.total_timesteps = total_timesteps
        self.model_params = model_params
        self.start_time = time.time()
        self.console = Console()
        self._blowfish_idx = 0
        self._last_render = 0.0

    def render(self, stats: Dict[str, Any], force: bool = False):
        """Renders the dashboard table to the console."""
        now = time.time()
        # Cap render rate at 10 Hz unless forced
        if not force and (now - self._last_render < 0.1):
            return
        self._last_render = now

        c1 = "[cyan]"
        c2 = "[white]"
        b1 = "[bright_cyan]"
        b2 = "[bright_white]"

        uptime = now - self.start_time
        steps = stats.get("steps", 0)
        sps = stats.get("sps", 0.0)
        epoch = stats.get("epoch", 0)

        # Header with blowfish animation
        puff = " " * (self._blowfish_idx % 6)
        self._blowfish_idx = (self._blowfish_idx + 1) % 12

        # Hardware stats
        gpu_pct = stats.get("gpu_pct", 0.0)
        vram_used = stats.get("vram_used_gb", 0.0)
        vram_total = stats.get("vram_total_gb", 0.0)
        ram_gb = stats.get("ram_gb", 0.0)

        remaining_str = f"{b2}Calculating...{c2}"
        if sps > 0 and self.total_timesteps > steps:
            remaining_str = format_duration((self.total_timesteps - steps) / sps, b2, c2)
        elif self.total_timesteps <= steps:
            remaining_str = f"{b2}Complete{c2}"

        dashboard = Table(
            box=box.ROUNDED,
            expand=True,
            show_header=False,
            border_style="bright_cyan"
        )

        header_table = Table(box=None, expand=True, show_header=False)
        header_table.add_column(justify="left", width=30)
        header_table.add_column(justify="center", width=12)
        header_table.add_column(justify="center", width=18)
        header_table.add_column(justify="right", width=12)

        header_table.add_row(
            f"{b1}PufferLib {b2}4.0 {puff}🐡",
            f"{c1}GPU: {b2}{gpu_pct:.0f}{c2}%",
            f"{c1}VRAM: {b2}{vram_used:.1f}{c2}/{b2}{vram_total:.0f}{c2}G",
            f"{c1}RAM: {b2}{ram_gb:.1f}{c2}G",
        )
        dashboard.add_row(header_table)

        # Summary Table
        summary = Table(box=None, expand=True)
        summary.add_column(f"{c1}Summary", justify="left", vertical="top", width=10)
        summary.add_column(f"{c1}Value", justify="right", vertical="top", width=14)
        summary.add_row(f"{c2}Env", f"{b2}{self.env_name}")
        summary.add_row(f"{c2}Params", abbreviate(self.model_params, b2, c2))
        summary.add_row(f"{c2}Steps", abbreviate(steps, b2, c2))
        summary.add_row(f"{c2}SPS", abbreviate(sps, b2, c2))
        summary.add_row(f"{c2}Epoch", f"{b2}{epoch}")
        summary.add_row(f"{c2}Uptime", format_duration(uptime, b2, c2))
        summary.add_row(f"{c2}Remaining", remaining_str)

        # Performance Table
        rollout_time = stats.get("perf/rollout", 0.0)
        train_time = stats.get("perf/train", 0.0)
        total_cycle = max(rollout_time + train_time, 1e-6)

        perf = Table(box=None, expand=True, show_header=False)
        perf.add_column(f"{c1}Performance", justify="left", width=10)
        perf.add_column(f"{c1}Time", justify="right", width=8)
        perf.add_column(f"{c1}%", justify="right", width=4)
        perf.add_row(*format_perf("Evaluate", b1, total_cycle, rollout_time, b2, c2))
        perf.add_row(*format_perf("  C-SIMD", b2, total_cycle, rollout_time * 0.9, b2, c2))
        perf.add_row(*format_perf("Train", b1, total_cycle, train_time, b2, c2))
        perf.add_row(*format_perf("  PPO", b2, total_cycle, train_time, b2, c2))

        # Losses Table
        losses = Table(box=None, expand=True)
        losses.add_column(f"{c1}Losses", justify="left", width=14)
        losses.add_column(f"{c1}Value", justify="right", width=10)
        losses.add_row(f"{b2}policy", f"{b2}{stats.get('loss/policy', 0.0):.4f}")
        losses.add_row(f"{b2}value", f"{b2}{stats.get('loss/value', 0.0):.4f}")
        losses.add_row(f"{b2}entropy", f"{b2}{stats.get('loss/entropy', 0.0):.4f}")

        center_row = Table(box=None, expand=True, pad_edge=False)
        center_row.add_row(summary, perf, losses)
        dashboard.add_row(center_row)

        # User Stats (Bottom section)
        stats_table = Table(box=None, expand=True, pad_edge=False)
        dashboard.add_row(stats_table)

        left = Table(box=None, expand=True)
        right = Table(box=None, expand=True)
        stats_table.add_row(left, right)

        left.add_column(f"{c1}Mathematical Metrics", justify="left", width=20)
        left.add_column(f"{c1}Value", justify="right", width=12)
        right.add_column(f"{c1}RL Telemetry", justify="left", width=20)
        right.add_column(f"{c1}Value", justify="right", width=12)

        cur_loss = stats.get("env/current_loss", 0.0)
        min_loss = stats.get("env/min_loss", 0.0)
        wins = stats.get("env/wins", 0)
        ep_ret = stats.get("env/episode_return", 0.0)

        left.add_row(f"{b2}current_loss", f"[yellow]{cur_loss:.6f}[/yellow]")
        left.add_row(f"{b2}min_loss_achieved", f"[bold green]{min_loss:.6f}[/bold green]")
        left.add_row(f"{b2}target_threshold", f"{b2}0.000100")

        archive_cells = stats.get("env/archive_cells", 0)
        archive_min = stats.get("env/archive_min", min_loss)
        if archive_cells > 0:
            left.add_row(f"{b2}archive_milestones", f"[bold cyan]{archive_cells}[/bold cyan]")
            left.add_row(f"{b2}archive_min_loss", f"[bold magenta]{archive_min:.6f}[/bold magenta]")

        right.add_row(f"{b2}episode_return", f"{b2}{ep_ret:.2f}")
        right.add_row(f"{b2}solve_certificates", f"[bold cyan]{wins}[/bold cyan]")
        status_override = stats.get("status_override", None)
        if status_override:
            status_color = "red" if "REFUTED" in status_override else "magenta"
            status_str = f"[bold {status_color}]{status_override}[/]"
        elif wins > 0:
            status_str = "[bold green]SOLVED[/bold green]"
        else:
            status_str = "[bold yellow]SEARCHING[/bold yellow]"
        right.add_row(f"{b2}status", status_str)

        # Render cleanly to terminal
        with self.console.capture() as capture:
            self.console.print(dashboard)

        output = capture.get()
        # Move cursor to home and print captured frame
        sys.stdout.write("\033[H" + output)
        sys.stdout.flush()
