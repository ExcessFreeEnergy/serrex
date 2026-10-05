"""
Project Noyer: High-Performance Lie Group Untangling & Mathematical Discovery Engine
"""

from noyer.cayley_search import CayleySearchSwarm
from noyer.cli import main
from noyer.compiler import compile_problem_spec
from noyer.solver import solve_instance
from noyer.verifier import simplify_word, verify_certificate

__all__ = [
    "CayleySearchSwarm",
    "compile_problem_spec",
    "main",
    "simplify_word",
    "solve_instance",
    "verify_certificate",
]
