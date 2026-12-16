from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ORDERINGS = {"default": -1, "natural": 0, "amd": 2, "metis": 3, "nesdis": 4}


@dataclass(frozen=True)
class SolverOptions:
    """Static solver settings.

    platform: "cpu" or "gpu" to override the device of the input values.
    ordering: CHOLMOD fill-reducing ordering (CPU factorization and the selected inverse).
    cudss_*: cuDSS configuration values (-1 keeps the cuDSS default).
    """

    platform: Literal["cpu", "gpu"] | None = None
    ordering: Literal["default", "natural", "amd", "metis", "nesdis"] = "default"
    cudss_reordering_alg: int = -1
    cudss_factorization_alg: int = -1
    cudss_solve_alg: int = -1
    cudss_ir_steps: int = -1

    def __post_init__(self) -> None:
        if self.platform not in (None, "cpu", "gpu"):
            raise ValueError(f"unknown platform {self.platform!r}")
        if self.ordering not in ORDERINGS:
            raise ValueError(f"unknown ordering {self.ordering!r}")
