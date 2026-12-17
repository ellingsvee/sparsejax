from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sparsejax.pattern import Pattern


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (int, float, np.number)) or (
        isinstance(value, (jax.Array, np.ndarray)) and np.ndim(value) == 0
    )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SparseMatrix:
    """Sparse matrix: traced values on a static Pattern (values are in canonical CSR order)."""

    values: jax.Array
    pattern: Pattern = field(metadata=dict(static=True))

    def __post_init__(self) -> None:
        shape = getattr(self.values, "shape", None)
        if shape is not None and (len(shape) == 0 or shape[-1] != self.pattern.nnz):
            raise ValueError(
                f"values must have shape (..., {self.pattern.nnz}), got {shape}"
            )

    @property
    def shape(self) -> tuple[int, int]:
        return self.pattern.shape

    @property
    def nnz(self) -> int:
        return self.pattern.nnz

    @property
    def dtype(self) -> np.dtype:
        return self.values.dtype

    @property
    def T(self) -> SparseMatrix:
        return SparseMatrix(
            self.values[..., self.pattern.transpose_perm], self.pattern.transpose
        )

    def todense(self) -> jax.Array:
        """Dense copy of the matrix."""
        dense = jnp.zeros(
            (*self.values.shape[:-1], *self.shape), dtype=self.values.dtype
        )
        return dense.at[..., self.pattern.rows, self.pattern.cols].set(self.values)

    def with_values(self, values: jax.Array) -> SparseMatrix:
        """Same pattern, new values."""
        return SparseMatrix(jnp.asarray(values), self.pattern)

    def astype(self, dtype: Any) -> SparseMatrix:
        return SparseMatrix(self.values.astype(dtype), self.pattern)

    def __repr__(self) -> str:
        return f"SparseMatrix(shape={self.shape}, nnz={self.nnz}, dtype={self.values.dtype})"

    def __neg__(self) -> SparseMatrix:
        return SparseMatrix(-self.values, self.pattern)

    def __mul__(self, other: Any) -> SparseMatrix:
        if _is_scalar(other):
            return SparseMatrix(self.values * other, self.pattern)
        return NotImplemented

    def __rmul__(self, other: Any) -> SparseMatrix:
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> SparseMatrix:
        if _is_scalar(other):
            return SparseMatrix(self.values / other, self.pattern)
        return NotImplemented

    def __add__(self, other: Any) -> SparseMatrix:
        if isinstance(other, SparseMatrix):
            from sparsejax.ops import add

            return add(self, other)
        return NotImplemented

    def __sub__(self, other: Any) -> SparseMatrix:
        if isinstance(other, SparseMatrix):
            from sparsejax.ops import add

            return add(self, -other)
        return NotImplemented

    def __matmul__(self, other: Any) -> Any:
        from sparsejax.ops import matmul, spspmm

        if isinstance(other, SparseMatrix):
            return spspmm(self, other)
        if isinstance(other, (jax.Array, np.ndarray)):
            return matmul(self, jnp.asarray(other))
        return NotImplemented

    def __rmatmul__(self, other: Any) -> Any:
        from sparsejax.ops import matmul

        if isinstance(other, (jax.Array, np.ndarray)):
            other = jnp.asarray(other)
            if other.ndim == 1:
                return matmul(self.T, other)
            return matmul(self.T, other.T).T
        return NotImplemented
