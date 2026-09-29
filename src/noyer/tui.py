"""
Noyer PufferLib 5.0 Dynamic Terminal UI Dashboard:
Provides the authentic PufferLib 5.0 TUI dashboard with live hardware telemetry,
step cycle evaluation/training breakdowns, and generalized dynamic key pairing
for all environment metrics.
"""

import sys
import time
from typing import Any

from rich import box
from rich.console import Console
from rich.table import Table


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
    sec_int = int(seconds)
    d = f"{b2}{sec_int // 86400}{c2}d " if sec_int >= 86400 else ""
    h = f"{b2}{(sec_int // 3600) % 24}{c2}h " if sec_int >= 3600 else ""
    m = f"{b2}{(sec_int // 60) % 60}{c2}m " if sec_int >= 60 else ""
    s = f"{b2}{sec_int % 60}{c2}s"
    return f"{d}{h}{m}{s}".strip()


def format_perf(
    name: str,
    color: str,
    delta_ref: float,
    elapsed: float,
    b2: str = "[bright_white]",
    c2: str = "[white]",
) -> tuple[str, str, str]:
    """Formats duration and percentage of step cycle."""
    percent = 0 if delta_ref <= 0 else int(100 * elapsed / delta_ref)
    return f"{color}{name}", format_duration(elapsed, b2, c2), f"{b2}{percent:2d}{c2}%"


def format_metric_value(key: str, val: Any) -> str:
    """Dynamically formats telemetry values by type and scale."""
    if isinstance(val, str):
        if "SOLVED" in val:
            return f"[bold green]{val}[/bold green]"
        if "REFUTED" in val:
            return f"[bold red]{val}[/bold red]"
        if "BACKTRACKING" in val:
            return f"[bold magenta]{val}[/bold magenta]"
        if "SEARCHING" in val:
            return f"[bold yellow]{val}[/bold yellow]"
        return f"[bright_white]{val}[/bright_white]"

    if isinstance(val, (int, bool)):
        return f"[bright_white]{val}[/bright_white]"

    if isinstance(val, float):
        # Defect losses / small metrics: format with high precision
        if "loss" in key.lower() or "defect" in key.lower() or (abs(val) < 0.01 and val != 0.0):
            return f"[bright_cyan]{val:.6f}[/bright_cyan]"
        # General return / score / rate metrics
        if abs(val) >= 1000.0:
            return f"[bright_white]{val:.1f}[/bright_white]"
        return f"[bright_white]{val:.2f}[/bright_white]"

    return f"[bright_white]{val}[/bright_white]"


class PufferDashboard:
    """Authentic PufferLib 5.0 TUI Terminal Dashboard."""

    def __init__(self, env_name: str, total_timesteps: int, model_params: int = 32000):
        self.env_name = env_name
        self.total_timesteps = total_timesteps
        self.model_params = model_params
        self.start_time = time.time()
        self.console = Console()
        self._blowfish_frame = 0
        self._last_render = 0.0

    def render(self, stats: dict[str, Any], force: bool = False):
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

        # Responsive small-terminal compact mode (cols < 80 or rows <= 10)
        width = self.console.size.width
        height = self.console.size.height
        if width < 80 or height <= 10:
            compact_score = stats.get("env/current_loss", stats.get("env/score", 0.0))
            compact_line = (
                f"PufferLib 5.0  env={self.env_name}  steps={steps}  "
                f"SPS={sps:.0f}  loss={compact_score:.4f}  epoch={epoch}"
            )
            sys.stdout.write(f"\r{compact_line[:width]}")
            sys.stdout.flush()
            return

        # PufferLib 5.0 animated blowfish banner
        fish_span = 18
        fish_pos = (fish_span - 3) - (self._blowfish_frame % (fish_span - 2))
        self._blowfish_frame += 1
        fish_padding_left = " " * fish_pos
        fish_padding_right = " " * max(0, fish_span - 2 - fish_pos)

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
            box=box.ROUNDED, expand=True, show_header=False, border_style="bright_cyan"
        )

        # 1. Header Bar
        header_table = Table(box=None, expand=True, show_header=False)
        header_table.add_column(justify="left", width=36)
        header_table.add_column(justify="center", width=12)
        header_table.add_column(justify="center", width=18)
        header_table.add_column(justify="right", width=12)

        header_table.add_row(
            f"{b1}PufferLib {b2}5.0{c2} {fish_padding_left}🐡{fish_padding_right}",
            f"{c1}GPU: {b2}{gpu_pct:.0f}{c2}%",
            f"{c1}VRAM: {b2}{vram_used:.1f}{c2}/{b2}{vram_total:.0f}{c2}G",
            f"{c1}RAM: {b2}{ram_gb:.1f}{c2}G",
        )
        dashboard.add_row(header_table)

        # 2. Middle Grid: Summary | Performance | Losses
        summary = Table(box=None, expand=True)
        summary.add_column(f"{c1}Summary", justify="left", vertical="top", width=10)
        summary.add_column(f"{c1}Value", justify="right", vertical="top", width=14)
        summary.add_row(f"{c2}Env", f"{b2}{self.env_name}")
        summary.add_row(f"{c2}Params", abbreviate(self.model_params, b2, c2))
        summary.add_row(f"{c2}Steps", abbreviate(steps, b2, c2))
        summary.add_row(f"{c2}SPS", abbreviate(sps, b2, c2))
        summary.add_row(f"{c2}Epoch", f"{b2}{epoch}")
        summary.add_row(f"{c2}Uptime", format_duration(uptime, b2, c2))
        summary.add_row(f"{c2}To go", remaining_str)

        # Performance timing breakdown
        rollout_time = stats.get("perf/rollout", 0.0)
        train_time = stats.get("perf/train", 0.0)
        eval_env = stats.get("perf/eval_env", rollout_time * 0.85)
        eval_model = stats.get("perf/eval_model", rollout_time * 0.15)
        train_model = stats.get("perf/train_model", train_time * 0.90)
        train_misc = stats.get("perf/train_misc", train_time * 0.10)
        total_cycle = max(rollout_time + train_time, 1e-6)

        perf = Table(box=None, expand=True, show_header=False)
        perf.add_column(f"{c1}Performance", justify="left", width=10)
        perf.add_column(f"{c1}Time", justify="right", width=8)
        perf.add_column(f"{c1}%", justify="right", width=4)
        perf.add_row(*format_perf("Evaluate", b1, total_cycle, rollout_time, b2, c2))
        perf.add_row(*format_perf("  Env", b2, total_cycle, eval_env, b2, c2))
        perf.add_row(*format_perf("  Model", b2, total_cycle, eval_model, b2, c2))
        perf.add_row(*format_perf("Train", b1, total_cycle, train_time, b2, c2))
        perf.add_row(*format_perf("  Model", b2, total_cycle, train_model, b2, c2))
        perf.add_row(*format_perf("  Misc", b2, total_cycle, train_misc, b2, c2))

        # Losses
        losses = Table(box=None, expand=True)
        losses.add_column(f"{c1}Losses", justify="left", width=14)
        losses.add_column(f"{c1}Value", justify="right", width=10)
        for k, v in stats.items():
            if k.startswith("loss/"):
                loss_name = k[5:]
                losses.add_row(f"{b2}{loss_name}", f"{b2}{v:.4f}")
        if losses.row_count == 0:
            losses.add_row(f"{b2}policy", f"{b2}{stats.get('loss/policy', 0.0):.4f}")
            losses.add_row(f"{b2}value", f"{b2}{stats.get('loss/value', 0.0):.4f}")
            losses.add_row(f"{b2}entropy", f"{b2}{stats.get('loss/entropy', 0.0):.4f}")

        center_row = Table(box=None, expand=True, pad_edge=False)
        center_row.add_row(summary, perf, losses)
        dashboard.add_row(center_row)

        # 3. Dynamic User Telemetry (Bottom Section)
        # PufferLib 5.0 scans all keys prefixed with 'env/' and pairs them dynamically
        env_items = []
        for k, v in stats.items():
            if k.startswith("env/") and k != "env/n":
                env_items.append((k[4:], v))

        # Include status indicator if present
        status_override = stats.get("status_override", None)
        if status_override:
            env_items.append(("status", status_override))
        elif stats.get("env/wins", 0) > 0:
            env_items.append(("status", "SOLVED"))
        elif "status" not in [item[0] for item in env_items]:
            env_items.append(("status", "SEARCHING"))

        stats_table = Table(box=None, expand=True, pad_edge=False)
        dashboard.add_row(stats_table)

        left = Table(box=None, expand=True)
        right = Table(box=None, expand=True)
        stats_table.add_row(left, right)

        left.add_column(f"{c1}Telemetry", justify="left", width=22)
        left.add_column(f"{c1}Value", justify="right", width=12)
        right.add_column(f"{c1}Telemetry", justify="left", width=22)
        right.add_column(f"{c1}Value", justify="right", width=12)

        for idx, (metric_name, val) in enumerate(env_items):
            target_col = left if (idx % 2 == 0) else right
            formatted_val = format_metric_value(metric_name, val)
            target_col.add_row(f"{b2}{metric_name}", formatted_val)

        # Render cleanly to terminal
        with self.console.capture() as capture:
            self.console.print(dashboard)

        output = capture.get()
        # Move cursor to home and print captured frame
        sys.stdout.write("\033[H" + output)
        sys.stdout.flush()
