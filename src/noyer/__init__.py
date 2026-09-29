"""
Project Noyer: High-Performance Lie Group Untangling & Mathematical Discovery Engine
"""

from noyer.cli import main
from noyer.compiler import compile_problem_spec
from noyer.env_bridge import NoyerVecEnv
from noyer.solver import NoyerPolicy, solve_instance
from noyer.verifier import simplify_word, verify_certificate

__all__ = [
    "NoyerPolicy",
    "NoyerVecEnv",
    "compile_problem_spec",
    "main",
    "simplify_word",
    "solve_instance",
    "verify_certificate",
]
