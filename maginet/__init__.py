"""MagiNet — Zero-search neural Rubik's Cube solver (Melchior, Balthasar & Casper).

Quick start:
    >>> from maginet import magi, magi_open, magi_flash, magi_full
    >>> res = magi.solve("R U R' F2 D L2 B U2 R2 F' D2 L U B2 R' D F2 U' L2")
    >>> print(res.solved, res.qtm, res.solution)
"""

from maginet.api import (
    SolveResult,
    Solver,
    list_models,
    load,
    magi,
    magi_flash,
    magi_full,
    magi_open,
    solve,
)
from maginet.registry import HF_REPO_ID, IntegrityError

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "HF_REPO_ID",
    "IntegrityError",
    "SolveResult",
    "Solver",
    "list_models",
    "load",
    "solve",
    "magi",
    "magi_open",
    "magi_flash",
    "magi_full",
]
