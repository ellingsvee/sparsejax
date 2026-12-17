from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from sparsejax.matrix import SparseMatrix
from sparsejax.pattern import Pattern


@dataclass(frozen=True)
class _UnionPlan:
    pattern: Pattern
    a_positions: np.ndarray
    b_positions: np.ndarray


@dataclass(frozen=True)
class _ProductPlan:
    pattern: Pattern
    a_index: np.ndarray
    b_index: np.ndarray
    c_index: np.ndarray


def _scatter_add(
    shape: tuple[int, ...], dtype: jnp.dtype, positions: np.ndarray, values: jax.Array
) -> jax.Array:
    return (
        jnp.zeros(shape, dtype=dtype)
        .at[..., positions]
        .add(values, indices_are_sorted=True)
    )


@lru_cache(maxsize=256)
def _union_plan(a: Pattern, b: Pattern) -> _UnionPlan:
    rows = np.concatenate([a.rows, b.rows])
    cols = np.concatenate([a.cols, b.cols])
    pattern, positions = Pattern.from_coo(rows, cols, a.shape)
    return _UnionPlan(pattern, positions[: a.nnz], positions[a.nnz :])


@lru_cache(maxsize=256)
def _product_plan(a: Pattern, b: Pattern) -> _ProductPlan:
    b_counts = np.diff(b.indptr).astype(np.int64)
    counts = b_counts[a.cols]
    total = int(counts.sum())
    a_index = np.repeat(np.arange(a.nnz, dtype=np.int64), counts)
    offsets = np.repeat(np.cumsum(counts) - counts, counts)
    b_index = (
        np.repeat(b.indptr[:-1].astype(np.int64)[a.cols], counts)
        + np.arange(total, dtype=np.int64)
        - offsets
    )
    pattern, c_index = Pattern.from_coo(
        a.rows[a_index], b.cols[b_index], (a.shape[0], b.shape[1])
    )
    order = np.argsort(c_index, kind="stable")
    dtype = np.int64 if max(total, a.nnz, b.nnz) > np.iinfo(np.int32).max else np.int32
    return _ProductPlan(
        pattern,
        a_index[order].astype(dtype),
        b_index[order].astype(dtype),
        c_index[order].astype(dtype),
    )


def add(a: SparseMatrix, b: SparseMatrix) -> SparseMatrix:
    """Sparse sum on the union of the two patterns."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} and {b.shape}")
    dtype = jnp.result_type(a.values, b.values)
    if a.pattern == b.pattern:
        return SparseMatrix((a.values + b.values).astype(dtype), a.pattern)
    plan = _union_plan(a.pattern, b.pattern)
    batch = jnp.broadcast_shapes(a.values.shape[:-1], b.values.shape[:-1])
    shape = (*batch, plan.pattern.nnz)
    out = jnp.zeros(shape, dtype=dtype)
    out = out.at[..., plan.a_positions].add(a.values.astype(dtype))
    out = out.at[..., plan.b_positions].add(b.values.astype(dtype))
    return SparseMatrix(out, plan.pattern)


def matmul(a: SparseMatrix, x: jax.Array) -> jax.Array:
    """Product of a sparse matrix with a dense vector (n,) or matrix (n, k)."""
    x = jnp.asarray(x)
    if x.ndim not in (1, 2) or x.shape[0] != a.shape[1]:
        raise ValueError(f"cannot multiply {a.shape} with {x.shape}")
    dtype = jnp.result_type(a.values, x)
    gathered = x[a.pattern.cols].astype(dtype)
    values = a.values.astype(dtype)
    contrib = values[..., :, None] * gathered if x.ndim == 2 else values * gathered
    batch = a.values.shape[:-1]
    shape = (*batch, a.shape[0], *x.shape[1:])
    out = jnp.zeros(shape, dtype=dtype)
    index = (
        (Ellipsis, a.pattern.rows, slice(None))
        if x.ndim == 2
        else (Ellipsis, a.pattern.rows)
    )
    return out.at[index].add(contrib, indices_are_sorted=True)


def spspmm(a: SparseMatrix, b: SparseMatrix) -> SparseMatrix:
    """Sparse-sparse product; the output pattern is the structural product."""
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"cannot multiply {a.shape} with {b.shape}")
    plan = _product_plan(a.pattern, b.pattern)
    dtype = jnp.result_type(a.values, b.values)
    products = a.values[..., plan.a_index].astype(dtype) * b.values[
        ..., plan.b_index
    ].astype(dtype)
    return SparseMatrix(
        _scatter_add(
            (*products.shape[:-1], plan.pattern.nnz), dtype, plan.c_index, products
        ),
        plan.pattern,
    )


def scale_rows(a: SparseMatrix, d: jax.Array) -> SparseMatrix:
    """diag(d) @ a."""
    return SparseMatrix(a.values * jnp.asarray(d)[..., a.pattern.rows], a.pattern)


def scale_cols(a: SparseMatrix, d: jax.Array) -> SparseMatrix:
    """a @ diag(d)."""
    return SparseMatrix(a.values * jnp.asarray(d)[..., a.pattern.cols], a.pattern)


def symmetrize(a: SparseMatrix) -> SparseMatrix:
    """(a + a.T) / 2."""
    return 0.5 * add(a, a.T)


@lru_cache(maxsize=256)
def _band_positions(pattern: Pattern, k: int, upper: bool) -> np.ndarray:
    offset = pattern.cols.astype(np.int64) - pattern.rows.astype(np.int64)
    return np.flatnonzero(offset >= k if upper else offset <= k)


def triu(a: SparseMatrix, k: int = 0) -> SparseMatrix:
    """Entries on and above the k-th diagonal."""
    positions = _band_positions(a.pattern, k, True)
    return SparseMatrix(a.values[..., positions], a.pattern.select(positions))


def tril(a: SparseMatrix, k: int = 0) -> SparseMatrix:
    """Entries on and below the k-th diagonal."""
    positions = _band_positions(a.pattern, k, False)
    return SparseMatrix(a.values[..., positions], a.pattern.select(positions))


def diagonal(a: SparseMatrix) -> jax.Array:
    """Dense main diagonal."""
    positions = a.pattern.diag_positions
    size = min(a.shape)
    out = jnp.zeros((*a.values.shape[:-1], size), dtype=a.values.dtype)
    return out.at[..., a.pattern.rows[positions]].set(a.values[..., positions])
