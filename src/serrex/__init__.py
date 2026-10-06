"""
Project Serrex: High-Performance Lie Group Untangling & Mathematical Discovery Engine
"""

from serrex.cayley_search import CayleySearchSwarm
from serrex.cli import main
from serrex.compiler import compile_problem_spec
from serrex.solver import solve_instance
from serrex.verifier import simplify_word, verify_certificate

__all__ = [
    "CayleySearchSwarm",
    "compile_problem_spec",
    "main",
    "simplify_word",
    "solve_instance",
    "verify_certificate",
]
