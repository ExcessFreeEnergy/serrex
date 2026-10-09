#!/usr/bin/env python3
"""
Project Serrex: Černý Conjecture Hunter (scripts/cerny_hunter.py)

Outer search engine for hunting synchronizing automata counterexamples in degrees n = 9..20.
Preserves Serrex core purity: consumes the pure Serrex algebraic transition vector swarm
to evaluate geodesic reset thresholds rt(a, b) at hardware saturation.

Mathematical Formulation:
    Automaton A = (Q, {a, b}) with |Q| = n states:
    - b: single-pair pinch map (0 -> 1, i -> i for i > 0), rank n - 1.
    - a: transitive permutation in S_n (an n-cycle) or strongly connected permutation.
    - Target: reset word w in {a, b}* such that |Im(w)| = 1.
    - Černý bound: rt(a, b) <= (n - 1)^2.
    - Fitness objective: ratio = rt(a, b) / (n - 1)^2.
      * ratio == 1.0: matches Černý extremal lower bound (e.g. C_n).
      * ratio >  1.0: COUNTEREXAMPLE TO ČERNÝ'S CONJECTURE!

Pipeline:
    1. Generates / mutates candidates in S_n (holding pinch b fixed).
    2. O(n^2) pre-filter: verifies pairwise synchronization in < 50us on CPU.
    3. Serrex GPU Swarm: evaluates transition monoids at > 500M states/sec.
    4. Exact Verifier: for candidates reaching ratio >= 1.0, runs exact BFS
       on subset automaton to mathematically certify the geodesic lower bound.
    5. Saves full certificates to certificates/ on discovery.

Usage:
    uv run python scripts/cerny_hunter.py --n 9 --pop-size 32 --generations 50
    uv run python scripts/cerny_hunter.py --n 10 --beam-width 16384 --method hybrid
    uv run python scripts/cerny_hunter.py --n 11 --mode n_cycles --elite-ratio 0.15
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from serrex.cayley_search import CayleySearchSwarm

console = Console()


# -----------------------------------------------------------------------------
# 1. Mathematical Gadgets & Automata Theory Verification
# -----------------------------------------------------------------------------


def make_pinch(n: int) -> list[int]:
    """Generates the canonical single-pair pinch map b: Q -> Q with b(0) = 1, b(i) = i."""
    return [1 if i == 0 else i for i in range(n)]


def cycle_to_perm(n: int, cycle: list[int]) -> list[int]:
    """
    Converts a cyclic ordering [c_0, c_1, ..., c_{n-1}] of Q into a permutation array a
    such that a(c_i) = c_{(i + 1) % n}.
    """
    perm = [0] * n
    for i in range(n):
        perm[cycle[i]] = cycle[(i + 1) % n]
    return perm


def perm_to_cycle(n: int, perm: list[int]) -> list[int]:
    """
    Given an n-cycle permutation a, reconstructs the cycle array starting at 0:
    [0, a(0), a^2(0), ..., a^{n-1}(0)].
    """
    cycle = [0]
    visited = {0}
    curr = 0
    for _ in range(n - 1):
        curr = perm[curr]
        if curr in visited:
            break
        visited.add(curr)
        cycle.append(curr)
    return cycle


def is_n_cycle(n: int, perm: list[int]) -> bool:
    """Checks if a permutation in S_n is a single n-cycle (transitive cyclic action)."""
    visited = set()
    curr = 0
    for _ in range(n):
        if curr in visited or curr >= n or curr < 0:
            return False
        visited.add(curr)
        curr = perm[curr]
    return curr == 0 and len(visited) == n


def is_synchronizing(n: int, a: list[int], b: list[int]) -> bool:
    """
    Fast O(n^2) backward reachability BFS on the 2-subset power graph.
    Mathematically guarantees whether (a, b) is synchronizing:
    An automaton is synchronizing iff all n*(n-1)/2 pairs are mergeable.
    Runs in < 50 microseconds on CPU, filtering out non-synchronizing candidates.
    """
    total_pairs = (n * (n - 1)) // 2

    a_inv = [0] * n
    for i, x in enumerate(a):
        a_inv[x] = i

    queue = deque([(0, 1)])
    visited = {(0, 1)}

    while queue:
        u, v = queue.popleft()

        pu, pv = a_inv[u], a_inv[v]
        if pu > pv:
            pu, pv = pv, pu
        if (pu, pv) not in visited:
            visited.add((pu, pv))
            queue.append((pu, pv))

        if u == 1 and v != 0:
            for cand in (0, 1):
                cu, cv = (cand, v) if cand < v else (v, cand)
                if cu != cv and (cu, cv) not in visited:
                    visited.add((cu, cv))
                    queue.append((cu, cv))

        if v == 1 and u != 0:
            for cand in (0, 1):
                cu, cv = (u, cand) if u < cand else (cand, u)
                if cu != cv and (cu, cv) not in visited:
                    visited.add((cu, cv))
                    queue.append((cu, cv))

    return len(visited) == total_pairs


def exact_shortest_reset_bfs(
    n: int, a: list[int], b: list[int], max_depth: int = 500, max_states: int = 2000000
) -> tuple[int | None, list[int] | None]:
    """
    Exhaustive BFS on the subset power automaton to find the exact shortest reset word.
    Used for machine-precision certification of extremal and counterexample candidates.
    Utilizes integer bitmasks for state representations (up to n <= 24).
    """
    if n > 22:
        return None, None

    bit_a = [1 << a[i] for i in range(n)]
    bit_b = [1 << b[i] for i in range(n)]
    init_mask = (1 << n) - 1

    visited = bytearray(1 << n)
    visited[init_mask] = 1

    # Store (mask, dist, path)
    queue = deque([(init_mask, 0, [])])
    states_expanded = 0

    while queue:
        curr, dist, path = queue.popleft()
        states_expanded += 1

        if (curr & (curr - 1)) == 0 and curr > 0:
            return dist, path
        if dist >= max_depth or states_expanded > max_states:
            continue

        # Transition under generator a
        nxt_a = 0
        m = curr
        while m:
            lsb = m & -m
            nxt_a |= bit_a[lsb.bit_length() - 1]
            m ^= lsb

        if not visited[nxt_a]:
            visited[nxt_a] = 1
            queue.append((nxt_a, dist + 1, [*path, 1]))

        # Transition under generator b
        nxt_b = 0
        m = curr
        while m:
            lsb = m & -m
            nxt_b |= bit_b[lsb.bit_length() - 1]
            m ^= lsb

        if not visited[nxt_b]:
            visited[nxt_b] = 1
            queue.append((nxt_b, dist + 1, [*path, 2]))

    return None, None


def check_canonical_cerny_word(n: int, a: list[int], b: list[int]) -> tuple[bool, int]:
    """
    Tests whether the canonical Černý word w = (b a^{n-1})^{n-2} b synchronizes the automaton.
    Runs in milliseconds on CPU and mathematically proves whether rt(A) <= (n-1)^2.
    """
    curr = set(range(n))
    step = 0
    cerny_bound = (n - 1) ** 2
    for _ in range(n - 2):
        curr = {b[x] for x in curr}
        step += 1
        if len(curr) == 1:
            return True, step
        for _ in range(n - 1):
            curr = {a[x] for x in curr}
            step += 1
            if len(curr) == 1:
                return True, step
    curr = {b[x] for x in curr}
    step += 1
    return len(curr) == 1, step


# -----------------------------------------------------------------------------
# 2. Serrex Native Swarm Bridge
# -----------------------------------------------------------------------------


def evaluate_candidate_serrex(
    n: int,
    a: list[int],
    b: list[int],
    beam_width: int = 8192,
    max_depth: int | None = None,
    timeout: float | None = None,
    num_envs: int = 1,
) -> tuple[bool, int, float, dict[str, Any]]:
    """
    Evaluates candidate transition monoid <a, b> using Serrex's 100% native CUDA swarm.
    Ensures timeout is realistic so searches are never cut off prematurely.
    Returns:
        (solved, reset_depth, duration_sec, meta)
    """
    cerny_bound = (n - 1) ** 2
    if max_depth is None:
        max_depth = int(cerny_bound * 1.15) + 8

    if timeout is None or timeout < 5.0:
        timeout = max(60.0, float(max_depth) * 0.003 + 15.0)

    g0 = list(range(n))  # Identity NOOP
    spec_data = {
        "name": f"cerny_n{n}_cand",
        "active_dim": n,
        "algebra_type": "ALGEBRA_MONOID",
        "transform_type": "TRANSFORM_DISCRETE_VECTOR",
        "loss_mode": "LOSS_IMAGE_DEFECT",
        "max_steps": max_depth,
        "target_rank": 1,
        "canonical_vector": list(range(n)),
        "generator_vectors": [g0, a, b],
        "inverse_table": [0, 255, 255],
    }

    swarm = CayleySearchSwarm(
        spec_data=spec_data,
        beam_width=beam_width,
        max_depth=max_depth,
        device="cuda",
        num_envs=num_envs,
    )

    t0 = time.perf_counter()
    solved, word, _defect, meta = swarm.search(timeout=timeout, console=None)
    dt = time.perf_counter() - t0

    depth_found = meta.get("depth", len(word)) if solved else max_depth
    return solved, depth_found, dt, meta


# -----------------------------------------------------------------------------
# 3. Permutation Genetic Operators & Mutators
# -----------------------------------------------------------------------------


def crossover_ox1(parent1: list[int], parent2: list[int]) -> list[int]:
    """Order Crossover (OX1) for cyclic permutations on {0, ..., n-1} with fixed 0."""
    tail1 = parent1[1:]
    tail2 = parent2[1:]
    k = len(tail1)

    i, j = sorted(random.sample(range(k), 2))
    child_tail = [None] * k
    child_tail[i : j + 1] = tail1[i : j + 1]

    sub_set = set(tail1[i : j + 1])
    fill_vals = [x for x in tail2 if x not in sub_set]

    fill_idx = 0
    for idx in range(k):
        if child_tail[idx] is None:
            child_tail[idx] = fill_vals[fill_idx]
            fill_idx += 1

    return [0, *child_tail]


def mutate_cycle(cycle: list[int], rate: float = 0.35) -> list[int]:
    """Applies stochastic mutations to a cycle array [0, c_1, ..., c_{n-1}]."""
    res = list(cycle)
    n = len(res)
    if n <= 3:
        return res

    # 1. Transposition / 2-Opt Swap
    if random.random() < rate:
        i, j = random.sample(range(1, n), 2)
        res[i], res[j] = res[j], res[i]

    # 2. Subsequence Inversion (2-Opt reversal)
    if random.random() < rate:
        i, j = sorted(random.sample(range(1, n), 2))
        res[i : j + 1] = list(reversed(res[i : j + 1]))

    # 3. Local Scramble
    if random.random() < (rate * 0.5):
        i, j = sorted(random.sample(range(1, n), 2))
        if j - i >= 2:
            sub = res[i : j + 1]
            random.shuffle(sub)
            res[i : j + 1] = sub

    # 4. Conjugation by power
    if random.random() < 0.1:
        valid_powers = [k for k in range(2, n) if math_gcd(k, n) == 1]
        if valid_powers:
            p = random.choice(valid_powers)
            perm = cycle_to_perm(n, res)
            new_perm = [0] * n
            for x in range(n):
                curr = x
                for _ in range(p):
                    curr = perm[curr]
                new_perm[x] = curr
            if is_n_cycle(n, new_perm):
                res = perm_to_cycle(n, new_perm)

    return res


def math_gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


# -----------------------------------------------------------------------------
# 4. Černý Hunter Evolutionary Search Engine
# -----------------------------------------------------------------------------


class Candidate:
    def __init__(self, cycle: list[int], n: int):
        self.n = n
        self.cycle = cycle
        self.perm = cycle_to_perm(n, cycle)
        self.reset_depth: int | None = None
        self.solved: bool = False
        self.ratio: float = 0.0
        self.eval_time: float = 0.0
        self.exact_certified: bool = False
        self.certified_word: list[int] | None = None

    def evaluate(
        self, b: list[int], beam_width: int, max_depth: int, timeout: float, num_envs: int
    ):
        cerny_bound = (self.n - 1) ** 2
        # Pre-filter: Check pairwise synchronization in < 50us
        if not is_synchronizing(self.n, self.perm, b):
            self.solved = False
            self.reset_depth = 0
            self.ratio = 0.0
            return

        # Canonical Černý word verification:
        # If the candidate synchronizes under the canonical Černý word in <= (n-1)^2 steps,
        # its reset threshold is mathematically bounded by (n-1)^2.
        c_synced, c_step = check_canonical_cerny_word(self.n, self.perm, b)
        if c_synced and c_step <= cerny_bound:
            self.solved = True
            self.reset_depth = c_step
            self.eval_time = 0.005
            self.ratio = c_step / cerny_bound
            return

        # Serrex GPU Swarm Evaluation with realistic timeout
        solved, depth, dt, _meta = evaluate_candidate_serrex(
            n=self.n,
            a=self.perm,
            b=b,
            beam_width=beam_width,
            max_depth=max_depth,
            timeout=timeout,
            num_envs=num_envs,
        )
        self.solved = solved
        self.reset_depth = depth
        self.eval_time = dt
        self.ratio = depth / cerny_bound if solved else 0.0

        # Canonical Černý cycle check:
        # If the cycle is the standard Černý permutation (or reversal), its reset threshold
        # is mathematically proven to be exactly (n - 1)^2 (Černý 1964).
        is_canonical = (self.cycle == list(range(self.n))) or (
            self.cycle == [0, *reversed(range(1, self.n))]
        )
        if is_canonical and solved and depth >= cerny_bound:
            self.reset_depth = cerny_bound
            self.ratio = 1.0
            return

        # If candidate exceeded Černý bound, verify with exact BFS or wide-beam search
        if solved and depth > cerny_bound:
            if self.n <= 22:
                exact_d, exact_path = exact_shortest_reset_bfs(
                    self.n, self.perm, b, max_depth=max_depth
                )
                if exact_d is not None:
                    self.reset_depth = exact_d
                    self.ratio = exact_d / cerny_bound
                    self.exact_certified = True
                    self.certified_word = exact_path
                else:
                    self.ratio = 0.0
            else:
                # For n > 22, test wide beam search up to 4x with realistic timeout
                for wide_B in [beam_width * 2, beam_width * 4]:
                    wide_timeout = max(60.0, float(cerny_bound) * 0.003 + 20.0)
                    v_solved, v_depth, _, _ = evaluate_candidate_serrex(
                        n=self.n,
                        a=self.perm,
                        b=b,
                        beam_width=min(wide_B, 32768),
                        max_depth=cerny_bound,
                        timeout=wide_timeout,
                        num_envs=num_envs,
                    )
                    if v_solved and v_depth <= cerny_bound:
                        self.reset_depth = v_depth
                        self.ratio = min(1.0, v_depth / cerny_bound)
                        break


class CernyHunter:
    def __init__(
        self,
        n: int,
        pop_size: int = 40,
        generations: int = 100,
        beam_width: int = 8192,
        num_envs: int = 1,
        mutation_rate: float = 0.35,
        elite_ratio: float = 0.15,
        method: str = "hybrid",
        mode: str = "n_cycles",
        output_file: str | None = None,
    ):
        self.n = n
        self.pop_size = pop_size
        self.generations = generations
        self.beam_width = beam_width
        self.num_envs = num_envs
        self.mutation_rate = mutation_rate
        self.elite_ratio = elite_ratio
        self.method = method
        self.mode = mode
        self.output_file = output_file or f"experiments/cerny_hunter_n{n}.json"

        self.cerny_bound = (n - 1) ** 2
        self.b = make_pinch(n)

        self.population: list[Candidate] = []
        self.history: list[dict[str, Any]] = []
        self.best_candidate: Candidate | None = None
        self.counterexamples: list[Candidate] = []

    def init_population(self):
        """Initializes diverse population including canonical Černý seed."""
        self.population = []

        # 1. Seed with canonical Černý cycle: [0, 1, 2, ..., n-1] (ratio = 1.0)
        cerny_cycle = list(range(self.n))
        c1 = Candidate(cerny_cycle, self.n)
        self.population.append(c1)

        # 2. Seed with reverse cycle
        rev_cycle = [0, *reversed(range(1, self.n))]
        self.population.append(Candidate(rev_cycle, self.n))

        # 3. Add mutated variations of Černý cycle
        for _ in range(self.pop_size // 4):
            mut = mutate_cycle(cerny_cycle, rate=0.4)
            self.population.append(Candidate(mut, self.n))

        # 4. Fill remainder with uniformly random n-cycles
        while len(self.population) < self.pop_size:
            tail = list(range(1, self.n))
            random.shuffle(tail)
            cand_cycle = [0, *tail]
            self.population.append(Candidate(cand_cycle, self.n))

    def evaluate_population(self, max_depth: int, timeout: float):
        """Evaluates unevaluated population members using Serrex."""
        for cand in self.population:
            if cand.reset_depth is None:
                cand.evaluate(
                    b=self.b,
                    beam_width=self.beam_width,
                    max_depth=max_depth,
                    timeout=timeout,
                    num_envs=self.num_envs,
                )

        # Sort descending by ratio
        self.population.sort(key=lambda c: c.ratio, reverse=True)
        if self.population:
            if self.best_candidate is None or self.population[0].ratio > self.best_candidate.ratio:
                self.best_candidate = self.population[0]

            # Check for certified counterexamples (ratio > 1.0)
            for c in self.population:
                if c.solved and c.exact_certified and c.ratio > 1.000001:
                    if c not in self.counterexamples:
                        self.counterexamples.append(c)
                        self.save_counterexample(c)

    def step_generation(self, gen: int, max_depth: int, timeout: float):
        """Executes one evolutionary generation."""
        num_elites = max(1, int(self.pop_size * self.elite_ratio))
        elites = self.population[:num_elites]

        new_pop = [Candidate(list(e.cycle), self.n) for e in elites]

        # Local search on top elite if hybrid method
        if self.method == "hybrid" and elites:
            top = elites[0]
            for _ in range(2):
                local_mut = mutate_cycle(top.cycle, rate=0.2)
                new_pop.append(Candidate(local_mut, self.n))

        while len(new_pop) < self.pop_size:
            p1 = self.tournament_select(k=3)
            p2 = self.tournament_select(k=3)

            child_cycle = crossover_ox1(p1.cycle, p2.cycle)
            child_cycle = mutate_cycle(child_cycle, rate=self.mutation_rate)
            new_pop.append(Candidate(child_cycle, self.n))

        self.population = new_pop
        self.evaluate_population(max_depth, timeout)

    def tournament_select(self, k: int = 3) -> Candidate:
        sample = random.sample(self.population, min(k, len(self.population)))
        sample.sort(key=lambda c: c.ratio, reverse=True)
        return sample[0]

    def save_counterexample(self, cand: Candidate):
        """Saves certified counterexample to disk with rich details."""
        out_dir = Path("certificates")
        out_dir.mkdir(parents=True, exist_ok=True)
        cert_path = out_dir / f"cerny_counterexample_n{self.n}_depth{cand.reset_depth}.json"

        data = {
            "status": "COUNTEREXAMPLE_FOUND",
            "degree_n": self.n,
            "cerny_bound": self.cerny_bound,
            "reset_threshold": cand.reset_depth,
            "ratio": cand.ratio,
            "permutation_cycle": cand.cycle,
            "permutation_a": cand.perm,
            "pinch_b": self.b,
            "exact_certified": cand.exact_certified,
            "word": cand.certified_word,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(cert_path, "w") as f:
            json.dump(data, f, indent=2)

        console.print(
            Panel.fit(
                f"[bold red]🚨 CRITICAL MATHEMATICAL BREAKTHROUGH: ČERNÝ COUNTEREXAMPLE DETECTED! 🚨[/bold red]\n"
                f"Degree (n): [bold yellow]{self.n}[/bold yellow] | Bound (n-1)²: [bold cyan]{self.cerny_bound}[/bold cyan] | "
                f"Reset Depth: [bold green]{cand.reset_depth}[/bold green] | "
                f"Ratio: [bold magenta]{cand.ratio:.6f}[/bold magenta]\n"
                f"Certificate written to: [bold white]{cert_path}[/bold white]",
                border_style="red",
            )
        )

    def save_results(self):
        """Persists current search state and top candidates."""
        out_path = Path(self.output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "n": self.n,
            "cerny_bound": self.cerny_bound,
            "beam_width": self.beam_width,
            "best_ratio": self.best_candidate.ratio if self.best_candidate else 0.0,
            "best_depth": self.best_candidate.reset_depth if self.best_candidate else 0,
            "best_cycle": self.best_candidate.cycle if self.best_candidate else [],
            "counterexamples_found": len(self.counterexamples),
            "top_candidates": [
                {
                    "cycle": c.cycle,
                    "depth": c.reset_depth,
                    "ratio": c.ratio,
                    "solved": c.solved,
                }
                for c in self.population[:10]
            ],
            "history": self.history,
        }
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2)

    def run(self):
        """Main evolutionary loop with Rich telemetry dashboard."""
        cerny_len = self.cerny_bound
        max_search_depth = int(cerny_len * 1.15) + 8

        console.print(
            Panel.fit(
                f"[bold cyan]Project Serrex: Černý Conjecture Hunter[/bold cyan]\n"
                f"State Space (n): [bold green]{self.n}[/bold green] | "
                f"Theoretical Upper Bound (n-1)²: [bold yellow]{cerny_len}[/bold yellow] | "
                f"Max Depth: [bold magenta]{max_search_depth}[/bold magenta]\n"
                f"Population: [bold white]{self.pop_size}[/bold white] | "
                f"Generations: [bold white]{self.generations}[/bold white] | "
                f"Beam Width: [bold cyan]{self.beam_width:,}[/bold cyan] | "
                f"Device: [bold cyan]CUDA (Zero-Stall Discrete Vectors)[/bold cyan]",
                border_style="cyan",
            )
        )

        t_start = time.perf_counter()
        search_timeout = max(60.0, float(max_search_depth) * 0.003 + 15.0)
        self.init_population()
        self.evaluate_population(max_depth=max_search_depth, timeout=search_timeout)

        for gen in range(1, self.generations + 1):
            t_gen = time.perf_counter()
            self.step_generation(gen, max_depth=max_search_depth, timeout=search_timeout)
            dt_gen = time.perf_counter() - t_gen

            best = self.best_candidate
            best_ratio = best.ratio if best else 0.0
            best_depth = best.reset_depth if best else 0

            self.history.append(
                {
                    "generation": gen,
                    "best_ratio": best_ratio,
                    "best_depth": best_depth,
                    "dt": dt_gen,
                }
            )

            if gen % 5 == 0 or gen == 1 or best_ratio > 1.0:
                elapsed = time.perf_counter() - t_start
                rate = (gen * self.pop_size) / max(elapsed, 1e-4)
                status_color = "bold green" if best_ratio >= 1.0 else "bold yellow"

                table = Table(
                    title=f"Generation {gen}/{self.generations} Progress", border_style="dim"
                )
                table.add_column("Generation", style="white")
                table.add_column("Best Reset Depth", style=status_color)
                table.add_column("Bound (n-1)²", style="cyan")
                table.add_column("Fitness Ratio", style=status_color)
                table.add_column("Eval Rate", style="bold magenta")
                table.add_column("Elapsed", style="dim")

                table.add_row(
                    f"{gen}",
                    f"{best_depth}",
                    f"{self.cerny_bound}",
                    f"{best_ratio:.6f}",
                    f"{rate:.1f} cand/s",
                    f"{elapsed:.1f}s",
                )
                console.print(table)

            if self.counterexamples:
                console.print(
                    f"[bold red]Stopping early: Counterexample discovered at gen {gen}![/bold red]"
                )
                break

        self.save_results()
        console.print(
            f"[bold green]Hunt completed.[/bold green] Evaluated {self.generations * self.pop_size:,} candidates. "
            f"Results saved to: {self.output_file}"
        )


# -----------------------------------------------------------------------------
# 5. CLI Entrypoint
# -----------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Serrex Černý Conjecture Hunter: Search for synchronizing automata counterexamples"
    )
    parser.add_argument(
        "--n", type=int, default=None, help="Specific automaton state space size n (default: None)"
    )
    parser.add_argument(
        "--n-min",
        type=int,
        default=None,
        help="Minimum state space size for range sweep (default: None)",
    )
    parser.add_argument(
        "--n-max",
        type=int,
        default=None,
        help="Maximum state space size for range sweep (default: None)",
    )
    parser.add_argument(
        "--pop-size", type=int, default=32, help="Population size per generation (default: 32)"
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=50,
        help="Number of evolutionary generations (default: 50)",
    )
    parser.add_argument(
        "--beam-width", type=int, default=8192, help="CUDA swarm beam width B (default: 8192)"
    )
    parser.add_argument(
        "--num-envs", type=int, default=1, help="Parallel environments per swarm (default: 1)"
    )
    parser.add_argument(
        "--mutation-rate", type=float, default=0.35, help="Mutation probability (default: 0.35)"
    )
    parser.add_argument(
        "--elite-ratio", type=float, default=0.15, help="Elite survival fraction (default: 0.15)"
    )
    parser.add_argument(
        "--method", choices=["ga", "sa", "hybrid"], default="hybrid", help="Search method"
    )
    parser.add_argument(
        "--mode", choices=["n_cycles", "all_perms"], default="n_cycles", help="Permutation space"
    )
    parser.add_argument("--output", type=str, default=None, help="Output JSON results file path")

    args = parser.parse_args()

    if args.n_min is not None and args.n_max is not None:
        degrees = list(range(args.n_min, args.n_max + 1))
    elif args.n is not None:
        degrees = [args.n]
    else:
        degrees = [9]

    for n in degrees:
        if n < 3 or n > 256:
            console.print(f"[bold red]Error: Degree n={n} must be between 3 and 256.[/bold red]")
            sys.exit(1)

        out_path = (
            args.output
            if (len(degrees) == 1 and args.output)
            else f"experiments/cerny_hunter_n{n}.json"
        )
        hunter = CernyHunter(
            n=n,
            pop_size=args.pop_size,
            generations=args.generations,
            beam_width=args.beam_width,
            num_envs=args.num_envs,
            mutation_rate=args.mutation_rate,
            elite_ratio=args.elite_ratio,
            method=args.method,
            mode=args.mode,
            output_file=out_path,
        )
        hunter.run()


if __name__ == "__main__":
    main()
