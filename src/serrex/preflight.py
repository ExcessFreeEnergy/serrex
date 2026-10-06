"""
Serrex Pre-Flight Geodesic Bound Checker:
Computes the exact O(d^3) invariant Riemannian / Cartan distance function
on the non-compact symmetric space M = SL(d, R) / SO(d) and Sp(2n, R) / U(n).

By the triangle inequality on Hadamard manifolds:
    d_Cartan(S0, I) <= sum_{j=1}^k d_Cartan(G_wj, I) <= k * Delta_max
This provides a strict mathematical lower bound on proof horizon:
    k_min = ceil(d_Cartan(S0, I) / Delta_max)
    k_expected = ceil(1.5 * k_min)  (accounting for discrete Cayley graph tortuosity)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from rich.panel import Panel
from rich.table import Table


def compute_cartan_distance(matrix: np.ndarray | list[list[float]]) -> float:
    """
    Computes the canonical Riemannian / Cartan distance between matrix M and identity I
    on the non-compact symmetric space SL(d, R) / SO(d):
        d_Cartan(M, I) = sqrt( sum_{i=1}^d (ln sigma_i(M))^2 )
    where sigma_i are the singular values of M.
    """
    m = np.asarray(matrix, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.size == 0:
        return 0.0

    sv = np.linalg.svd(m, compute_uv=False)
    # Clamp to avoid log(0) or negative singular values
    sv = np.maximum(sv, 1e-15)
    log_sv = np.log(sv)
    return float(np.sqrt(np.sum(log_sv**2)))


def compute_max_generator_capacity(
    generators: list[np.ndarray] | list[list[list[float]]],
) -> float:
    """
    Computes the maximum single-step geodesic capacity across discrete generators:
        Delta_max = max_{a in {0..m-1}} d(G_a, I)
    """
    max_delta = 0.0
    for g in generators:
        d = compute_cartan_distance(g)
        if d > max_delta:
            max_delta = d
    if max_delta < 1e-4 and generators:
        # Generators are orthogonal/compact (all singular values == 1.0, e.g. SU(N) in SO(2N))
        # Compute geodesic distance on the compact Lie group SO(d) via matrix logarithm eigenvalues
        for g in generators:
            m = np.asarray(g, dtype=np.complex128)
            eigs = np.linalg.eigvals(m)
            angles = np.angle(eigs)
            d = float(np.sqrt(np.sum(angles**2)))
            if d > max_delta:
                max_delta = d
    return max(max_delta, 1e-6)


def preflight_check(
    spec_data: dict[str, Any],
    max_steps: int = 64,
    tortuosity: float = 1.5,
    auto_scale: bool = True,
    requested_max_steps: int | None = None,
) -> dict[str, Any]:
    """
    Performs pre-flight validation of problem instance before rollout allocation.
    Calculates mathematical floor k_min and validates / auto-scales max_steps.

    Args:
        spec_data: Problem specification dict containing canonical_a and generators.
        max_steps: Configured maximum steps per episode.
        tortuosity: Finsler tortuosity factor in discrete Cayley graphs (default: 1.5).
        auto_scale: If True, automatically scales max_steps to at least k_expected if max_steps < k_min.
        requested_max_steps: Alias for max_steps.

    Returns:
        dict containing preflight metrics, k_min, k_expected, and effective max_steps.
    """
    if requested_max_steps is not None:
        max_steps = requested_max_steps

    canonical_a = spec_data.get("canonical_a")
    generators = spec_data.get("generators", [])

    if canonical_a is None or not generators:
        return {
            "d_cartan": 0.0,
            "cartan_distance": 0.0,
            "delta_max": 1.0,
            "max_generator_capacity": 1.0,
            "k_min": 1,
            "k_expected": max_steps,
            "original_max_steps": max_steps,
            "effective_max_steps": max_steps,
            "auto_scaled": False,
            "is_group_element": False,
            "status": "PASS",
            "warning": False,
            "message": "No canonical matrix or generators to evaluate.",
        }

    mat_s0 = np.asarray(canonical_a, dtype=np.float64)
    sv_s0 = np.linalg.svd(mat_s0, compute_uv=False)
    min_sv = float(np.min(sv_s0)) if sv_s0.size > 0 else 0.0

    alg_type = spec_data.get("algebra_type", 0)
    loss_mode = spec_data.get("loss_mode", 0)
    is_monoid = alg_type in [1, "ALGEBRA_MONOID", "monoid", "semigroup"] or loss_mode in [
        4,
        5,
        6,
        "LOSS_TARGET_MATRIX",
        "LOSS_SUBSPACE_CONTAINMENT",
        "LOSS_PAIRWISE_SYNCHRONIZING",
        "target_matrix",
        "subspace_containment",
        "pairwise_synchronizing",
        "quotient_invariant",
    ]

    # Monoid / Irreversible algebraic element (singular / projector matrices)
    if is_monoid:
        target = np.asarray(spec_data.get("target_mask", np.eye(mat_s0.shape[0])), dtype=np.float64)
        from serrex.compiler import LOSS_MAP

        lm = LOSS_MAP.get(loss_mode, 0)
        if lm == 5:
            pi_s = target @ mat_s0
            dist = float(np.linalg.norm(mat_s0 - pi_s, "fro"))
        elif lm == 4:
            dist = float(np.linalg.norm(mat_s0 - target, "fro"))
        elif lm == 6:
            row_sums = np.sum(mat_s0, axis=1)
            sum_v_sq = float(np.sum(row_sums * row_sums))
            dim = mat_s0.shape[0]
            denom = float(dim * (dim - 1)) if dim > 1 else 1.0
            dist = float((float(dim * dim) - sum_v_sq) / denom)
        else:
            dist = float(np.linalg.norm(mat_s0, "fro"))

        max_delta = 0.0
        for g in generators:
            g_arr = np.asarray(g, dtype=np.float64)
            step_diff = float(np.linalg.norm(g_arr @ mat_s0 - mat_s0, "fro"))
            if step_diff > max_delta:
                max_delta = step_diff
        if max_delta < 1e-4:
            max_delta = 1.0

        k_min = math.ceil(dist / max_delta)
        k_min = max(1, k_min)
        k_expected = math.ceil(tortuosity * k_min)
        k_expected = max(k_min, k_expected)

        auto_scaled = False
        effective_max_steps = max_steps
        status = "PASS"
        msg = f"Monoid / Irreversible element: horizon {max_steps} >= floor {k_min}"
        if max_steps < k_min:
            if auto_scale:
                auto_scaled = True
                effective_max_steps = max(max_steps, k_expected)
                status = "AUTO_SCALED"
                msg = f"Monoid horizon {max_steps} < floor {k_min}! Auto-scaled to {effective_max_steps}."
            else:
                status = "FAIL"
                msg = f"Monoid horizon {max_steps} < floor {k_min} (dist = {dist:.4f}, max_delta = {max_delta:.4f})."

        return {
            "d_cartan": dist,
            "cartan_distance": dist,
            "delta_max": max_delta,
            "max_generator_capacity": max_delta,
            "k_min": k_min,
            "k_expected": k_expected,
            "original_max_steps": max_steps,
            "effective_max_steps": effective_max_steps,
            "auto_scaled": auto_scaled,
            "is_group_element": False,
            "status": status,
            "warning": auto_scaled or (status == "FAIL"),
            "message": msg,
        }

    # Non-invertible algebraic element (e.g. nilpotent Jordan block in Lie solvability)
    if min_sv < 1e-6:
        return {
            "d_cartan": 0.0,
            "cartan_distance": 0.0,
            "delta_max": 1.0,
            "max_generator_capacity": 1.0,
            "k_min": 1,
            "k_expected": max_steps,
            "original_max_steps": max_steps,
            "effective_max_steps": max_steps,
            "auto_scaled": False,
            "is_group_element": False,
            "status": "PASS",
            "warning": False,
            "message": "Algebraic element (singular / nilpotent coordinate frame).",
        }

    # Group element: compute exact Cartan / Riemannian geodesic bound
    d_cartan = compute_cartan_distance(mat_s0)
    delta_max = compute_max_generator_capacity(generators)

    # If generators are compact (Cartan capacity in GL/O is 0, e.g. SU(N) in SO(d)),
    # measure geodesic distance in the compact Lie group SO(d):
    gen_cartan_max = max((compute_cartan_distance(g) for g in generators), default=0.0)
    if gen_cartan_max < 1e-4:
        eigs_s0 = np.linalg.eigvals(np.asarray(mat_s0, dtype=np.complex128))
        d_cartan = float(np.sqrt(np.sum(np.angle(eigs_s0) ** 2)))

    k_min = math.ceil(d_cartan / delta_max)
    k_min = max(1, k_min)
    k_expected = math.ceil(tortuosity * k_min)
    k_expected = max(k_min, k_expected)

    auto_scaled = False
    effective_max_steps = max_steps
    status = "PASS"
    msg = f"Feasible: horizon {max_steps} >= floor {k_min}"

    if max_steps < k_min:
        if auto_scale:
            auto_scaled = True
            effective_max_steps = max(max_steps, k_expected)
            status = "AUTO_SCALED"
            msg = (
                f"Horizon {max_steps} shallower than floor {k_min}! "
                f"Auto-scaled to expected horizon {effective_max_steps}."
            )
        else:
            status = "FAIL"
            msg = (
                f"Horizon {max_steps} is shallower than mathematical floor {k_min} "
                f"(d_Cartan = {d_cartan:.4f}, Delta_max = {delta_max:.4f}). Run will fail."
            )

    return {
        "d_cartan": d_cartan,
        "cartan_distance": d_cartan,
        "delta_max": delta_max,
        "max_generator_capacity": delta_max,
        "k_min": k_min,
        "k_expected": k_expected,
        "original_max_steps": max_steps,
        "effective_max_steps": effective_max_steps,
        "auto_scaled": auto_scaled,
        "is_group_element": True,
        "status": status,
        "warning": auto_scaled or (status == "FAIL"),
        "message": msg,
    }


def format_preflight_panel(report: dict[str, Any]) -> Panel:
    """Renders a Rich console panel displaying the pre-flight geodesic bound report."""
    status = report["status"]
    if status == "PASS":
        status_style = "bold green"
        status_text = "PASS"
    elif status == "AUTO_SCALED":
        status_style = "bold yellow"
        status_text = "AUTO-SCALED"
    else:
        status_style = "bold red"
        status_text = "VIOLATION"

    table = Table.grid(padding=(0, 2))
    table.add_column(style="dim cyan", justify="right")
    table.add_column(style="bold white")

    if report["is_group_element"]:
        table.add_row("Cartan Distance d(S0, I):", f"{report['d_cartan']:.4f}")
        table.add_row("Max Generator Step Δ_max:", f"{report['delta_max']:.4f}")
        table.add_row("Mathematical Floor k_min:", f"{report['k_min']} steps")
        table.add_row("Expected Horizon k_exp:", f"{report['k_expected']} steps")
        if report["auto_scaled"]:
            table.add_row(
                "Horizon Adjustment:",
                f"[yellow]{report['original_max_steps']} -> {report['effective_max_steps']} steps[/yellow]",
            )
        else:
            table.add_row("Allocated Horizon:", f"{report['effective_max_steps']} steps")
        table.add_row(
            "Pre-Flight Verdict:",
            f"[{status_style}]{status_text}[/{status_style}] ({report['message']})",
        )
    else:
        table.add_row("Representation:", "Lie Algebra Element (nilpotent/coordinate frame)")
        table.add_row("Allocated Horizon:", f"{report['effective_max_steps']} steps")
        table.add_row("Pre-Flight Verdict:", f"[{status_style}]{status_text}[/{status_style}]")

    return Panel(
        table,
        title="[bold cyan]Pre-Flight Geodesic Bound Checker (Cartan Symmetric Space)[/bold cyan]",
        border_style="cyan",
    )
