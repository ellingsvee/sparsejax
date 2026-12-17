from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from sparsejax.construct import assemble
from sparsejax.matrix import SparseMatrix
from sparsejax.pattern import Pattern


def from_scipy(matrix: Any, dtype: Any = None) -> SparseMatrix:
    """Sparse matrix from any scipy.sparse matrix or array (duplicates summed)."""
    csr = sp.csr_array(matrix, copy=True)
    csr.sum_duplicates()
    csr.sort_indices()
    pattern = Pattern.from_csr(csr.indptr, csr.indices, csr.shape)
    return SparseMatrix(jnp.asarray(csr.data, dtype=dtype), pattern)


def to_scipy(a: SparseMatrix) -> sp.csr_array:
    """scipy CSR copy; the values must be concrete."""
    return sp.csr_array(
        (np.asarray(a.values), a.pattern.indices, a.pattern.indptr), shape=a.shape
    )


def from_bcoo(matrix: Any) -> SparseMatrix:
    """Sparse matrix from a 2-D jax.experimental.sparse.BCOO with concrete indices."""
    if matrix.ndim != 2 or matrix.n_batch != 0 or matrix.n_dense != 0:
        raise ValueError(
            "only 2-D BCOO matrices without batch or dense dimensions are supported"
        )
    try:
        indices = np.asarray(matrix.indices)
    except jax.errors.TracerArrayConversionError as error:
        raise ValueError(
            "BCOO indices must be concrete (build the pattern outside jit)"
        ) from error
    return pattern_values(matrix.data, indices[:, 0], indices[:, 1], matrix.shape)


def to_bcoo(a: SparseMatrix) -> Any:
    """jax.experimental.sparse.BCOO view of the matrix (jit compatible)."""
    from jax.experimental import sparse as jsparse

    indices = np.stack([a.pattern.rows, a.pattern.cols], axis=-1)
    return jsparse.BCOO(
        (a.values, jnp.asarray(indices)),
        shape=a.shape,
        indices_sorted=True,
        unique_indices=True,
    )


def pattern_values(
    values: jax.Array, row: Any, col: Any, shape: tuple[int, int]
) -> SparseMatrix:
    """Sparse matrix from values in a fixed external entry order (duplicates summed)."""
    pattern, positions = Pattern.from_coo(row, col, shape)
    return SparseMatrix(assemble(values, positions, pattern.nnz), pattern)


def from_asdex(values: jax.Array, sparsity: Any) -> SparseMatrix:
    """Sparse matrix from asdex `decompress_data` values and the matching asdex SparsityPattern."""
    return pattern_values(
        values,
        np.asarray(sparsity.rows),
        np.asarray(sparsity.cols),
        tuple(sparsity.shape),
    )
