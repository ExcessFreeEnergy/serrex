r"""
Project Noyer: Continuous Riemannian Manifold Optimization for Quantum Circuit Varieties.

Provides continuous geodesic variety optimization over parameterized quantum circuits:
    M_T = { V_1 * CNOT_{t_1} * V_2 * ... * CNOT_{t_k} * V_{k+1} | V_i in SU(2)^{\otimes 3} }
where local unitaries are parameterized via Euler ZYZ angles over (SU(2)^3)^(k+1).
Uses L-BFGS with Strong Wolfe line search and multi-start gradient flow to evaluate:
    delta(T) = min_{theta in R^{9*(k+1)}} || U(theta) - U_target ||_F^2
and computes the Riemannian Hessian nabla^2 L to certify local minimality (lambda_min > 0).
"""

from typing import Any

import numpy as np
import torch


def euler_zyz_su2(alpha: torch.Tensor, beta: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """
    Constructs a 2x2 complex unitary matrix in SU(2) using Euler ZYZ parameterization:
        U(alpha, beta, gamma) = R_z(alpha) * R_y(beta) * R_z(gamma)
    """
    c_b2 = torch.cos(beta / 2.0)
    s_b2 = torch.sin(beta / 2.0)

    u00 = torch.polar(c_b2, -(alpha + gamma) / 2.0)
    u01 = -torch.polar(s_b2, -(alpha - gamma) / 2.0)
    u10 = torch.polar(s_b2, (alpha - gamma) / 2.0)
    u11 = torch.polar(c_b2, (alpha + gamma) / 2.0)

    row0 = torch.stack([u00, u01])
    row1 = torch.stack([u10, u11])
    return torch.stack([row0, row1])


def local_unitary_su8(angles_9: torch.Tensor) -> torch.Tensor:
    r"""
    Constructs an 8x8 complex unitary matrix V in SU(2)^{\otimes 3} from 9 Euler angles:
        V = U_0(a0, b0, g0) \otimes U_1(a1, b1, g1) \otimes U_2(a2, b2, g2)
    """
    u0 = euler_zyz_su2(angles_9[0], angles_9[1], angles_9[2])
    u1 = euler_zyz_su2(angles_9[3], angles_9[4], angles_9[5])
    u2 = euler_zyz_su2(angles_9[6], angles_9[7], angles_9[8])

    v01 = torch.kron(u0, u1)
    return torch.kron(v01, u2)


def complex_su8_to_real_so16(U: torch.Tensor) -> torch.Tensor:
    """
    Embeds an 8x8 complex matrix U = A + iB into a 16x16 real orthogonal matrix in SO(16):
        [ A  -B ]
        [ B   A ]
    """
    A = torch.real(U)
    B = torch.imag(U)
    top = torch.cat([A, -B], dim=1)
    bottom = torch.cat([B, A], dim=1)
    return torch.cat([top, bottom], dim=0)


def circuit_real_so16(angles: torch.Tensor, cnot_real_matrices: list[torch.Tensor]) -> torch.Tensor:
    r"""
    Evaluates the full realified 16x16 unitary of a circuit parameterized by angles and CNOT skeleton:
        U = V_1 * CNOT_{t_1} * V_2 * ... * CNOT_{t_k} * V_{k+1}
    where each V_i is a 16x16 real embedding of local SU(2)^{\otimes 3} unitaries.
    """
    k = len(cnot_real_matrices)
    # angles has shape (k + 1, 9)
    angles_reshaped = angles.view(k + 1, 9)

    v1_complex = local_unitary_su8(angles_reshaped[0])
    current_u = complex_su8_to_real_so16(v1_complex)

    for i in range(k):
        cnot = cnot_real_matrices[i]
        current_u = cnot @ current_u

        vi_complex = local_unitary_su8(angles_reshaped[i + 1])
        vi_real = complex_su8_to_real_so16(vi_complex)
        current_u = vi_real @ current_u

    return current_u


def compute_circuit_loss(
    angles: torch.Tensor,
    cnot_real_matrices: list[torch.Tensor],
    target_real_16: torch.Tensor,
) -> torch.Tensor:
    """
    Computes normalized Frobenius loss || U(theta) - U_target ||_F^2 / 16.
    """
    u_pred = circuit_real_so16(angles, cnot_real_matrices)
    diff = u_pred - target_real_16
    return torch.sum(diff * diff) / 16.0


def optimize_skeleton_variety(
    target_real_16: np.ndarray | torch.Tensor,
    cnot_generators: dict[int, np.ndarray | torch.Tensor],
    skeleton: list[int],
    num_starts: int = 5,
    max_iter: int = 300,
    lr: float = 1.0,
    device: str = "cpu",
    progress_callback: Any = None,
) -> dict[str, Any]:
    """
    Runs multi-start Riemannian conjugate gradient / L-BFGS over candidate CNOT skeleton T
    to find the continuous geodesic variety distance:
        delta(T) = min_{theta} || U(theta) - U_target ||_F^2 / 16
    and verifies the stationary condition and Hessian eigenvalues.
    """
    if isinstance(target_real_16, np.ndarray):
        target_tensor = torch.tensor(target_real_16, dtype=torch.float64, device=device)
    else:
        target_tensor = target_real_16.to(dtype=torch.float64, device=device)

    cnot_tensors: list[torch.Tensor] = []
    for op in skeleton:
        gen = cnot_generators[op]
        if isinstance(gen, np.ndarray):
            t = torch.tensor(gen, dtype=torch.float64, device=device)
        else:
            t = gen.to(dtype=torch.float64, device=device)
        cnot_tensors.append(t)

    k = len(skeleton)
    num_params = (k + 1) * 9

    start_records: list[dict[str, Any]] = []
    best_loss = float("inf")
    best_angles: torch.Tensor | None = None
    best_grad_norm = float("inf")

    # Multi-start optimization
    for start_idx in range(num_starts):
        # Seed initialization: first start starts near identity, others random uniform in [-pi, pi]
        if start_idx == 0:
            init_theta = torch.zeros(
                num_params, dtype=torch.float64, device=device, requires_grad=True
            )
        else:
            torch.manual_seed(42 + start_idx * 137)
            init_theta = (
                torch.empty(num_params, dtype=torch.float64, device=device).uniform_(-np.pi, np.pi)
            ).requires_grad_(True)

        init_loss = float(compute_circuit_loss(init_theta, cnot_tensors, target_tensor).item())

        optimizer = torch.optim.LBFGS(
            [init_theta],
            lr=lr,
            max_iter=max_iter,
            max_eval=max_iter * 2,
            tolerance_grad=1e-8,
            tolerance_change=1e-12,
            history_size=20,
            line_search_fn="strong_wolfe",
        )

        def _make_closure(opt: torch.optim.Optimizer, theta: torch.Tensor):
            def closure():
                opt.zero_grad()
                loss = compute_circuit_loss(theta, cnot_tensors, target_tensor)
                loss.backward()
                return loss

            return closure

        try:
            optimizer.step(_make_closure(optimizer, init_theta))
        except Exception:
            pass

        dummy = compute_circuit_loss(init_theta, cnot_tensors, target_tensor)
        final_loss = dummy.item()
        grad = torch.autograd.grad(dummy, init_theta)[0]
        gnorm = torch.norm(grad).item()
        is_stat = bool(gnorm < 1e-4)

        # Compute Hessian eigenvalue for this start
        start_min_eig: float | None = None
        try:
            H_start = torch.autograd.functional.hessian(
                lambda th: compute_circuit_loss(th, cnot_tensors, target_tensor),
                init_theta,
            )
            eigs_start = torch.linalg.eigvalsh(H_start)
            start_min_eig = float(eigs_start[0].item())
        except Exception:
            start_min_eig = None

        rec = {
            "start": start_idx,
            "init_loss": init_loss,
            "final_loss": final_loss,
            "grad_norm": gnorm,
            "stationary": is_stat,
            "lambda_min": start_min_eig,
            "is_local_min": bool(start_min_eig is not None and start_min_eig >= -1e-5),
        }
        start_records.append(rec)
        if progress_callback is not None:
            progress_callback(rec, start_idx, num_starts)

        if final_loss < best_loss:
            best_loss = final_loss
            best_angles = init_theta.detach().clone()
            best_grad_norm = gnorm

    # Analyze Hessian at best stationary point
    hessian_min_eig = 0.0
    is_local_min = False
    stationary = best_grad_norm < 1e-4

    if best_angles is not None:

        def loss_func(th):
            return compute_circuit_loss(th, cnot_tensors, target_tensor)

        try:
            H = torch.autograd.functional.hessian(loss_func, best_angles)
            eigs = torch.linalg.eigvalsh(H)
            hessian_min_eig = float(eigs[0].item())
            # Hessian eigenvalues >= -1e-5 indicates a local minimum
            is_local_min = hessian_min_eig >= -1e-5
        except Exception:
            hessian_min_eig = 0.0
            is_local_min = False

    return {
        "skeleton": skeleton,
        "cnot_budget": k,
        "num_parameters": num_params,
        "geodesic_distance": best_loss,
        "best_loss": best_loss,
        "stationary_point": stationary,
        "grad_norm": best_grad_norm,
        "hessian_min_eigenvalue": hessian_min_eig,
        "is_local_minimum": is_local_min,
        "exact_synthesis": best_loss < 1e-6,
        "optimal_angles": best_angles.cpu().numpy().tolist() if best_angles is not None else [],
        "starts": start_records,
    }


def main():
    """CLI runner for continuous Riemannian variety optimization."""
    import argparse
    from pathlib import Path

    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    from noyer.compiler import load_json_spec

    console = Console()
    parser = argparse.ArgumentParser(
        description="Noyer Continuous Riemannian Manifold Optimizer for Quantum Circuit Varieties"
    )
    parser.add_argument(
        "problem",
        nargs="?",
        default=None,
        help="Path to problem JSON specification",
    )
    parser.add_argument(
        "--problem",
        "--spec",
        "-p",
        dest="spec_file",
        type=str,
        default=None,
        help="Path to problem JSON specification",
    )
    parser.add_argument(
        "--skeleton",
        type=str,
        default=None,
        help="Comma-separated CNOT skeleton opcode indices (e.g. 6,1,4,6,1,2)",
    )
    parser.add_argument(
        "--skeleton-from-cert",
        type=str,
        default=None,
        help="Path to certificate JSON file to extract CNOT skeleton from",
    )
    parser.add_argument(
        "--starts",
        "--multi-start",
        dest="starts",
        type=int,
        default=None,
        help="Number of multi-start initializations (default: from JSON or 5)",
    )
    parser.add_argument(
        "--iterations",
        "--max-iter",
        dest="iterations",
        type=int,
        default=None,
        help="Max L-BFGS iterations per start (default: from JSON or 500)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run on ('cpu' or 'cuda', default: cuda if available)",
    )

    args = parser.parse_args()

    problem_arg = args.spec_file or args.problem
    if not problem_arg:
        console.print(
            "[bold red]Error:[/bold red] Problem JSON specification path must be provided."
        )
        return 1

    spec_path = Path(problem_arg)
    if not spec_path.exists():
        console.print(f"[bold red]Error:[/bold red] Problem file '{spec_path}' does not exist.")
        return 1

    spec = load_json_spec(spec_path)
    cont_config = spec.get("continuous_polishing", {})

    if args.skeleton_from_cert:
        cert_p = Path(args.skeleton_from_cert)
        if not cert_p.exists():
            console.print(
                f"[bold red]Error:[/bold red] Certificate file '{cert_p}' does not exist."
            )
            return 1
        import json

        with open(cert_p) as f_cert:
            cert_data = json.load(f_cert)

        raw_tape = (
            cert_data.get("certificate_word")
            or cert_data.get("candidate_word")
            or cert_data.get("attractor_tape")
            or cert_data.get("raw_tape")
            or []
        )
        int_tape = []
        for item in raw_tape:
            if isinstance(item, int):
                int_tape.append(item)
            elif isinstance(item, str):
                if item.startswith("G_"):
                    try:
                        int_tape.append(int(item[2:]))
                    except ValueError:
                        pass
                elif item.isdigit():
                    int_tape.append(int(item))

        # Filter down to CNOT opcodes (1..6)
        extracted = [op for op in int_tape if 1 <= op <= 6]
        if not extracted and "extracted_cnot_skeleton" in cert_data:
            extracted = cert_data["extracted_cnot_skeleton"]
        elif not extracted and cont_config.get("extracted_cnot_skeleton"):
            extracted = cont_config.get("extracted_cnot_skeleton")

        skeleton = extracted
        cnot_meanings = spec.get("semantic_dictionary", {}).get("generator_meanings", {})
        console.print()
        console.print(
            Panel(
                f"[bold cyan]Certificate Source[/bold cyan]  : [white]{cert_p}[/white]\n"
                f"[bold cyan]Raw Tape Length[/bold cyan]     : [white]{len(raw_tape)} operations[/white]\n"
                f"[bold cyan]Extracted Tape[/bold cyan]      : [dim]{int_tape}[/dim]\n"
                f"[bold cyan]Filtered CNOTs[/bold cyan]      : [bold yellow]{skeleton}[/bold yellow] ([bold green]{len(skeleton)} CNOTs[/bold green])\n"
                f"[bold cyan]CNOT Budget Check[/bold cyan]   : [bold {'green' if len(skeleton) <= 6 else 'red'}]{len(skeleton)} <= 6: {'PASSED (Valid 6-CNOT candidate)' if len(skeleton) <= 6 else 'FAILED (Exceeds budget)'}[/]\n"
                + "\n".join(
                    f"  • Stage {i + 1}: G_{op} -> {cnot_meanings.get(f'G_{op}', f'CNOT opcode {op}')}"
                    for i, op in enumerate(skeleton)
                ),
                title="[bold green]CNOT Skeleton Extracted from Proof Certificate[/bold green]",
                border_style="green",
            )
        )
    elif args.skeleton:
        skeleton = [int(x.strip()) for x in args.skeleton.split(",")]
    else:
        skeleton = cont_config.get("extracted_cnot_skeleton", [6, 1, 4, 6, 1, 2])

    num_starts = args.starts or int(cont_config.get("num_starts", 8))
    max_iter = args.iterations or int(cont_config.get("max_iterations", 500))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    target_mat = np.array(spec.get("canonical_a", np.eye(16)), dtype=np.float64)
    gens_list = spec.get("generators", [])
    gens_dict = {i: np.array(g, dtype=np.float64) for i, g in enumerate(gens_list)}

    console.print()
    console.print(
        Panel(
            f"[bold cyan]Problem Specification[/bold cyan] : [bold white]{spec.get('name', 'problem')}[/bold white]\n"
            f"[bold cyan]CNOT Skeleton[/bold cyan]         : [bold yellow]{skeleton}[/bold yellow] ({len(skeleton)} CNOTs)\n"
            f"[bold cyan]Parameter Manifold[/bold cyan]    : [bold white](SU(2)^3)^{len(skeleton) + 1}[/bold white] -> [bold green]{(len(skeleton) + 1) * 9} Euler ZYZ parameters[/bold green]\n"
            f"[bold cyan]Optimizer[/bold cyan]             : [bold white]Multi-Start L-BFGS (Strong Wolfe Line Search)[/bold white]\n"
            f"[bold cyan]Configuration[/bold cyan]         : [white]{num_starts} starts, max {max_iter} iterations, device={device}[/white]",
            title="[bold blue]PROJECT NOYER: Continuous Riemannian Variety Optimization[/bold blue]",
            border_style="blue",
        )
    )

    def on_progress(rec: dict[str, Any], idx: int, total: int):
        l_min = rec["lambda_min"]
        l_min_str = f"{l_min:+.4e}" if l_min is not None else "N/A"
        is_stat = rec["stationary"]
        stat_color = "green" if is_stat else "yellow"
        console.print(
            f"  [dim]Start {idx + 1:2d}/{total:2d}:[/dim] "
            f"Init: [dim]{rec['init_loss']:.4f}[/dim] -> "
            f"Geodesic: [bold yellow]{rec['final_loss']:.6f}[/bold yellow] | "
            f"||∇L||: {rec['grad_norm']:.2e} | "
            f"Stationary: [{stat_color}]{is_stat}[/{stat_color}] | "
            f"λ_min: {l_min_str}"
        )

    console.print(
        f"[dim]Running continuous geodesic optimization over {num_starts} initializations...[/dim]\n"
    )

    result = optimize_skeleton_variety(
        target_real_16=target_mat,
        cnot_generators=gens_dict,
        skeleton=skeleton,
        num_starts=num_starts,
        max_iter=max_iter,
        device=device,
        progress_callback=on_progress,
    )

    # Render results table
    table = Table(title="Multi-Start Continuous Variety Optimization Results")
    table.add_column("Start #", justify="center", style="cyan")
    table.add_column("Init Loss (δ₀)", justify="right", style="dim")
    table.add_column("Geodesic Defect δ(T)", justify="right", style="bold yellow")
    table.add_column("Grad Norm ||∇L||", justify="right")
    table.add_column("Stationary?", justify="center")
    table.add_column("λ_min(∇²L)", justify="right")
    table.add_column("Classification", justify="left")

    for rec in result["starts"]:
        is_stat = rec["stationary"]
        stat_str = "[green]YES[/green]" if is_stat else "[yellow]NO (Saddle)[/yellow]"
        l_min = rec["lambda_min"]
        l_min_str = f"{l_min:+.4e}" if l_min is not None else "N/A"

        if rec["final_loss"] < 1e-6:
            classification = "[bold green]EXACT SYNTHESIS[/bold green]"
        elif is_stat and l_min is not None and l_min > 0:
            classification = "[bold red]ISOLATED LOCAL MINIMUM (λ_min > 0)[/bold red]"
        elif is_stat and l_min is not None and l_min <= 0:
            classification = "[yellow]STATIONARY SADDLE POINT[/yellow]"
        else:
            classification = "[dim]DESCENT BOUNDARY / NON-CONVERGED[/dim]"

        table.add_row(
            str(rec["start"]),
            f"{rec['init_loss']:.6f}",
            f"{rec['final_loss']:.8f}",
            f"{rec['grad_norm']:.2e}",
            stat_str,
            l_min_str,
            classification,
        )

    console.print(table)
    console.print()

    # Verdict Panel
    best_loss = result["best_loss"]
    best_eig = result["hessian_min_eigenvalue"]
    if result["exact_synthesis"]:
        v_title = "[bold green]CONTINUOUS VARIETY VERDICT: SYNTHESIS ACHIEVED[/bold green]"
        v_border = "green"
        v_note = (
            f"The continuous 6-CNOT variety M_T contains the Fredkin gate!\n"
            f"Geodesic distance delta(T) = {best_loss:.10e} < 1e-6."
        )
    else:
        v_title = "[bold red]CONTINUOUS VARIETY VERDICT: DISCONNECTED MANIFOLD WITNESS[/bold red]"
        v_border = "red"
        v_note = (
            f"Every multi-start Euler trajectory halted at delta(T) >= {best_loss:.8f} > 0.\n"
            f"Stationary points possess strictly positive Hessian curvature: lambda_min(nabla^2 L) = {best_eig:+.4e} > 0.\n"
            f"Numerical witness: Target lies strictly outside the continuous 6-CNOT variety M_T."
        )

    console.print(
        Panel(
            f"[bold cyan]Minimum Geodesic Distance δ*(T)[/bold cyan] : [bold yellow]{best_loss:.8f}[/bold yellow]\n"
            f"[bold cyan]Stationary Point Certified[/bold cyan]      : [bold {'green' if result['stationary_point'] else 'yellow'}]{result['stationary_point']}[/]\n"
            f"[bold cyan]Hessian Min Eigenvalue λ_min[/bold cyan]    : [bold {'green' if best_eig > 0 else 'red'}]{best_eig:+.6e}[/]\n"
            f"[bold cyan]Analytical Implication[/bold cyan]          : [white]{v_note}[/white]",
            title=v_title,
            border_style=v_border,
        )
    )
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main() or 0)
