from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sparsejax.matrix import SparseMatrix
from sparsejax.pattern import Pattern


def assemble(values: jax.Array, positions: np.ndarray, nnz: int) -> jax.Array:
    """Map values given in some entry order to canonical order, summing duplicates."""
    values = jnp.asarray(values)
    positions = np.asarray(positions)
    if positions.shape[0] == nnz and np.array_equal(positions, np.arange(nnz)):
        return values
    if positions.shape[0] == nnz and np.array_equal(np.sort(positions), np.arange(nnz)):
        return values[..., np.argsort(positions)]
    return (
        jnp.zeros((*values.shape[:-1], nnz), dtype=values.dtype)
        .at[..., positions]
        .add(values)
    )


def from_coo(
    values: jax.Array, row: Any, col: Any, shape: tuple[int, int]
) -> SparseMatrix:
    """Sparse matrix from COO triplets; duplicate entries are summed."""
    pattern, positions = Pattern.from_coo(row, col, shape)
    return SparseMatrix(assemble(values, positions, pattern.nnz), pattern)


def from_dense(dense: Any, pattern: Pattern | None = None) -> SparseMatrix:
    """Sparse matrix from a dense array; the pattern is the nonzeros unless given."""
    if pattern is None:
        concrete = np.asarray(dense)
        if concrete.ndim != 2:
            raise ValueError(f"expected a 2-D array, got shape {concrete.shape}")
        row, col = np.nonzero(concrete)
        pattern, _ = Pattern.from_coo(row, col, concrete.shape)
    dense = jnp.asarray(dense)
    return SparseMatrix(dense[..., pattern.rows, pattern.cols], pattern)


def eye(n: int, dtype: Any = None) -> SparseMatrix:
    """Sparse identity."""
    return diag(jnp.ones(n, dtype=dtype))


def diag(d: jax.Array) -> SparseMatrix:
    """Sparse diagonal matrix with diagonal d."""
    d = jnp.asarray(d)
    n = d.shape[-1]
    pattern = Pattern.from_csr(np.arange(n + 1), np.arange(n), (n, n))
    return SparseMatrix(d, pattern)


def bmat(blocks: Sequence[Sequence[SparseMatrix | None]]) -> SparseMatrix:
    """Assemble a sparse block matrix; None marks an empty block."""
    grid = [list(row) for row in blocks]
    n_rows = [
        _unique_size([b.shape[0] for b in row if b is not None], "row", i)
        for i, row in enumerate(grid)
    ]
    n_cols = [
        _unique_size(
            [row[j].shape[1] for row in grid if row[j] is not None], "column", j
        )
        for j in range(len(grid[0]))
    ]
    row_offsets = np.concatenate([[0], np.cumsum(n_rows)]).astype(np.int64)
    col_offsets = np.concatenate([[0], np.cumsum(n_cols)]).astype(np.int64)
    present = [
        (i, j, b)
        for i, row in enumerate(grid)
        for j, b in enumerate(row)
        if b is not None
    ]
    rows = np.concatenate(
        [b.pattern.rows.astype(np.int64) + row_offsets[i] for i, _, b in present]
    )
    cols = np.concatenate(
        [b.pattern.cols.astype(np.int64) + col_offsets[j] for _, j, b in present]
    )
    dtype = jnp.result_type(*[b.values for _, _, b in present])
    values = jnp.concatenate([b.values.astype(dtype) for _, _, b in present], axis=-1)
    return from_coo(values, rows, cols, (int(row_offsets[-1]), int(col_offsets[-1])))


def _unique_size(sizes: list[int], kind: str, index: int) -> int:
    if len(set(sizes)) != 1:
        raise ValueError(
            f"inconsistent or undetermined size of block {kind} {index}: {sizes}"
        )
    return sizes[0]
