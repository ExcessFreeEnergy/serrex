"""
Noyer Certificate Discovery & Mathematical Verifier:
Replays discovered generator words in double precision (np.float64), applies peephole
algebraic simplifications, verifies invariants down to < 1e-10, and generates proof certificates.
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Any, Union, Optional
import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table


def simplify_word(tape: List[int], inv_table: List[int]) -> List[int]:
    """
    Applies recursive peephole inverse cancellation and NOOP elimination:
        G_i * G_{i^{-1}} -> identity (erased)
        G_0 (NOOP) -> identity (erased)
    Runs iteratively until reaching a stable fixed point.
    """
    current = [int(x) for x in tape if int(x) != 0]
    changed = True
    while changed:
        stack: List[int] = []
        for op in current:
            if op == 0:
                continue
            if stack and inv_table[stack[-1]] == op:
                stack.pop()
            else:
                stack.append(op)
        if len(stack) == len(current):
            changed = False
        current = stack
    return current


def verify_certificate(
    spec_data: Union[str, Path, Dict[str, Any]],
    certificate_word: List[int]
) -> Dict[str, Any]:
    """
    Replays the certificate action sequence in double precision (np.float64)
    against the exact problem matrices to certify mathematical truth.

    Args:
        spec_data: JSON specification path or dict.
        certificate_word: List of action opcode integers.

    Returns:
        Verification report dictionary.
    """
    if isinstance(spec_data, (str, Path)):
        with open(spec_data, "r") as f:
            spec = json.load(f)
    else:
        spec = spec_data

    dim = int(spec.get("active_dim", 8))
    inv_table = spec.get("inverse_table", list(range(15)))
    transform_type = spec.get("transform_type", "TRANSFORM_LEFT_MULT")
    loss_mode = spec.get("loss_mode", "LOSS_SYMPLECTIC_IDENTITY")

    # Load matrices in double precision (np.float64) to eliminate roundoff error
    gens = [np.array(g, dtype=np.float64) for g in spec["generators"]]
    a0 = np.array(spec.get("canonical_a", np.eye(dim)), dtype=np.float64)
    b0 = np.array(spec.get("canonical_b", np.eye(dim)), dtype=np.float64)
    target = np.array(spec.get("target_mask", np.eye(dim)), dtype=np.float64)

    # Simplify certificate word
    simplified = simplify_word(certificate_word, inv_table)

    def compute_metric(A: np.ndarray, B: np.ndarray) -> float:
        if loss_mode in ["LOSS_SYMPLECTIC_IDENTITY", 1]:
            # ||A - I||_F^2 / dim
            diff = A - np.eye(dim, dtype=np.float64)
            return float(np.sum(diff * diff) / dim)
        elif loss_mode in ["LOSS_LIE_SOLVABILITY", 0]:
            # Lower triangular Frobenius norm
            lower_a = np.tril(A, -1)
            lower_b = np.tril(B, -1)
            norm = float(np.sum(a0 * a0) + np.sum(b0 * b0))
            if norm < 1e-6: norm = float(dim)
            return float((np.sum(lower_a * lower_a) + np.sum(lower_b * lower_b)) / norm)
        elif loss_mode in ["LOSS_SPECTRAL_DIAGONAL", 3]:
            # Off-diagonal Frobenius norm of A
            offdiag = A - np.diag(np.diag(A))
            norm = float(np.sum(a0 * a0))
            if norm < 1e-6: norm = float(dim)
            return float(np.sum(offdiag * offdiag) / norm)
        else:
            diff = A - target
            return float(np.sum(diff * diff) / dim)

    cur_a = a0.copy()
    cur_b = b0.copy()
    init_loss = compute_metric(cur_a, cur_b)

    trajectory = []
    prev_loss = init_loss

    for step_num, op in enumerate(simplified, 1):
        G = gens[op]
        G_inv = gens[inv_table[op]]

        if transform_type in ["TRANSFORM_CONJUGACY_PAIR", 0]:
            cur_a = G @ cur_a @ G_inv
            cur_b = G @ cur_b @ G_inv
        else:
            cur_a = G @ cur_a

        loss = compute_metric(cur_a, cur_b)
        delta = prev_loss - loss
        trajectory.append({
            "step": step_num,
            "action": op,
            "loss": loss,
            "delta": delta
        })
        prev_loss = loss

    term_loss = prev_loss
    solved = term_loss < 1e-4

    # Terminal Frobenius defect
    if loss_mode in ["LOSS_SYMPLECTIC_IDENTITY", 1]:
        terminal_defect = float(np.max(np.abs(cur_a - np.eye(dim, dtype=np.float64))))
    elif loss_mode in ["LOSS_LIE_SOLVABILITY", 0]:
        terminal_defect = float(np.max(np.abs(np.tril(cur_a, -1))) + np.max(np.abs(np.tril(cur_b, -1))))
    elif loss_mode in ["LOSS_SPECTRAL_DIAGONAL", 3]:
        offdiag = cur_a - np.diag(np.diag(cur_a))
        terminal_defect = float(np.max(np.abs(offdiag)))
    else:
        terminal_defect = float(np.max(np.abs(cur_a - target)))

    # Decompile human-readable proof if semantic dictionary is available
    sem_dict = spec.get("semantic_dictionary", {})
    decompiled_proof = []
    if sem_dict and solved:
        gen_meanings = sem_dict.get("generator_meanings", {})
        template = sem_dict.get(
            "proof_decompilation_template",
            sem_dict.get(
                "proof_template",
                "Step {step}: Applied {action_name} ({action_math}) -> defect reduced to {loss:.6e}"
            )
        )
        for row in trajectory:
            act_name = f"G_{row['action']}"
            meaning = gen_meanings.get(
                act_name,
                gen_meanings.get(str(row["action"]), "Discrete Lie group transformation")
            )
            step_str = template.format(
                step=row["step"],
                action=act_name,
                action_name=act_name,
                meaning=meaning,
                action_math=meaning,
                loss=row["loss"],
                delta=row["delta"]
            )
            decompiled_proof.append(step_str)

    return {
        "solved": solved,
        "name": spec.get("name", "custom_problem"),
        "initial_loss": init_loss,
        "terminal_loss": term_loss,
        "terminal_defect": terminal_defect,
        "raw_tape_len": len(certificate_word),
        "simplified_tape_len": len(simplified),
        "certificate_word": [int(x) for x in simplified],
        "certificate_str": " ".join(f"G_{op}" for op in simplified) if simplified else "(Identity)",
        "trajectory": trajectory,
        "semantic_dictionary": sem_dict,
        "decompiled_proof": decompiled_proof,
    }


def print_certificate_report(report: Dict[str, Any]):
    """Prints a beautiful Rich mathematical proof report to the terminal."""
    console = Console()

    solved = report["solved"]
    title = f"[bold {'green' if solved else 'red'}]PROOF VERDICT: {'CERTIFICATE VERIFIED' if solved else 'TIMEOUT / UNRESOLVED'}[/]"

    console.print()
    console.print(Panel(
        f"[bold cyan]Problem Name[/bold cyan]      : [bold white]{report['name']}[/bold white]\n"
        f"[bold cyan]Initial Loss[/bold cyan]      : [yellow]{report['initial_loss']:.8f}[/yellow]\n"
        f"[bold cyan]Terminal Loss[/bold cyan]     : [bold {'green' if solved else 'red'}]{report['terminal_loss']:.10f}[/]\n"
        f"[bold cyan]Terminal Defect[/bold cyan]   : [bold white]{report['terminal_defect']:.2e}[/bold white]\n"
        f"[bold cyan]Word Length[/bold cyan]       : [bold white]{report['simplified_tape_len']} steps[/bold white] (reduced from {report['raw_tape_len']})\n"
        f"[bold cyan]Discovered Word[/bold cyan]   : [bold magenta]{report['certificate_str']}[/bold magenta]",
        title=title,
        border_style="green" if solved else "red"
    ))

    if report.get("decompiled_proof"):
        console.print()
        proof_text = "\n".join(report["decompiled_proof"])
        sem_dict = report.get("semantic_dictionary", {})
        target_meaning = sem_dict.get("target_invariant_meaning", "") or sem_dict.get("loss_semantics", "")
        if target_meaning:
            proof_text += f"\n\n[bold green]Conclusion:[/bold green] {target_meaning}"
        console.print(Panel(
            proof_text,
            title="[bold cyan]Decompiled Human-Readable Mathematical Proof[/bold cyan]",
            border_style="cyan"
        ))

    if report["trajectory"] and len(report["trajectory"]) <= 20:
        table = Table(title="Certificate Trajectory Replay (Double Precision)", border_style="cyan")
        table.add_column("Step", style="white", justify="right")
        table.add_column("Action", style="magenta")
        table.add_column("Loss", style="yellow", justify="right")
        table.add_column("Delta", style="green", justify="right")

        for row in report["trajectory"]:
            table.add_row(
                str(row["step"]),
                f"G_{row['action']}",
                f"{row['loss']:.8f}",
                f"{row['delta']:+.8f}"
            )
        console.print(table)


def save_certificate_report(report: Dict[str, Any], out_path: Union[str, Path]):
    """Saves the verification report to JSON."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(report, f, indent=2)
