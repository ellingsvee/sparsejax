from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, runtime_checkable

import jax
import numpy as np


class BackendError(RuntimeError):
    pass


class BackendUnavailableError(BackendError):
    pass


class BackendExecutionError(BackendError):
    pass


class MatrixType(Enum):
    GENERAL = "general"
    SPD = "spd"
    SYMMETRIC = "symmetric"


@dataclass(frozen=True, slots=True)
class CallbackResult:
    shape: tuple[int, ...]
    dtype: np.dtype

    @property
    def descriptor(self) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(self.shape, self.dtype)

    def normalize(self, value) -> np.ndarray:
        result = np.asarray(value).astype(self.dtype, copy=False)
        if result.shape != self.shape:
            result = result.reshape(self.shape)
        return result


def require_square(shape: tuple[int, int], backend: str) -> None:
    if shape[0] != shape[1]:
        raise ValueError(f"{backend} requires a square matrix, got shape {shape}")


def require_method(method: str, allowed: tuple[str, ...], backend: str) -> str:
    if method not in allowed:
        choices = ", ".join(repr(choice) for choice in allowed)
        raise ValueError(
            f"{backend} does not support method {method!r}; expected one of: {choices}"
        )
    return method


@runtime_checkable
class BackendModule(Protocol):
    def solve(self, data, indices, shape, b, *, method: str = "lu") -> jax.Array: ...

    def cholesky_solve(self, data, indices, shape, b) -> jax.Array: ...

    def cholesky_solve_and_logdet(
        self, data, indices, shape, b
    ) -> tuple[jax.Array, jax.Array]: ...

    def logdet(self, data, indices, shape) -> jax.Array: ...

    def build_factor(self, data, indices, shape) -> Any: ...
