"""
Project Noyer: High-Performance Lie Group Untangling & Mathematical Discovery Engine
"""

from noyer.compiler import compile_problem_spec
from noyer.env_bridge import NoyerVecEnv
from noyer.solver import solve_instance, NoyerPolicy
from noyer.verifier import verify_certificate, simplify_word
from noyer.cli import main

__all__ = [
    "compile_problem_spec",
    "NoyerVecEnv",
    "solve_instance",
    "NoyerPolicy",
    "verify_certificate",
    "simplify_word",
    "main",
]
