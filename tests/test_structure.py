from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from sparsejax import SparseMatrix, SparseStructure, cholesky_solve, spmv, spsolve
from sparsejax._csr import coo_to_csr


def test_sparse_structure_can_share_pattern_across_values():
    structure = SparseStructure.from_coo([0, 1], [1, 0], (2, 2))

    A = structure.with_data(jnp.array([2.0, 3.0]))
    B = structure.with_data(jnp.array([5.0, 7.0]))

    assert isinstance(A, SparseMatrix)
    assert A.structure is structure
    assert B.structure is structure
    assert A.indices is B.indices
    np.testing.assert_allclose(np.asarray(A.to_dense()), [[0.0, 2.0], [3.0, 0.0]])
    np.testing.assert_allclose(np.asarray(B.to_dense()), [[0.0, 5.0], [7.0, 0.0]])


def test_sparse_matrix_accepts_structure_in_indices_position():
    structure = SparseStructure.from_coo([0], [0], (1, 1))
    A = SparseMatrix(jnp.array([1.0]), structure)

    assert A.structure is structure
    assert A.shape == (1, 1)


def test_csr_defaults_to_int64_for_int64_indices():
    indices = np.array([[0], [2**31]], dtype=np.int64)

    csr = coo_to_csr(indices, (1, 2**31 + 1))

    assert csr.indptr.dtype == np.int64
    assert csr.col_idx.dtype == np.int64
    assert csr.col_idx[0] == 2**31


def test_csr_marks_identity_order():
    indices = np.array([[0, 0, 1], [0, 2, 1]], dtype=np.int32)

    csr = coo_to_csr(indices, (2, 3))

    assert csr.order_is_identity


def test_csr_marks_non_identity_order():
    indices = np.array([[1, 0, 0], [1, 2, 0]], dtype=np.int32)

    csr = coo_to_csr(indices, (2, 3))

    assert not csr.order_is_identity


def test_csr_int32_path_rejects_large_indices():
    indices = np.array([[0], [2**31]], dtype=np.int64)

    with pytest.raises(OverflowError, match="int32"):
        coo_to_csr(indices, (1, 2**31 + 1), index_dtype=np.int32)


def test_sparse_matrix_normalizes_array_like_data():
    matrix = SparseMatrix([2.0], np.array([[0], [0]]), (1, 1))

    assert isinstance(matrix.data, jnp.ndarray)
    np.testing.assert_array_equal(matrix.to_dense(), [[2.0]])


@pytest.mark.parametrize("shape", [(2,), (2, 2, 2), (2, -1)])
def test_sparse_structure_rejects_invalid_shape(shape):
    with pytest.raises(ValueError, match="shape"):
        SparseStructure(np.empty((2, 0), dtype=np.int32), shape)


def test_from_dense_rejects_non_matrix_input():
    with pytest.raises(ValueError, match="2D"):
        SparseMatrix.from_dense(np.ones(3))


def test_solve_operations_reject_non_square_matrices_before_dispatch():
    matrix = SparseMatrix([1.0], np.array([[0], [0]]), (1, 2))

    with pytest.raises(ValueError, match="spsolve requires a square matrix"):
        spsolve(matrix, jnp.ones(1))
    with pytest.raises(ValueError, match="cholesky_solve requires a square matrix"):
        cholesky_solve(matrix, jnp.ones(1))


def test_cholesky_solve_rejects_invalid_rhs_rank():
    matrix = SparseMatrix([1.0], np.array([[0], [0]]), (1, 1))

    with pytest.raises(ValueError, match="1D or 2D"):
        cholesky_solve(matrix, jnp.ones((1, 1, 1)))


def test_spmv_rejects_rhs_with_more_than_two_dimensions():
    matrix = SparseMatrix([1.0], np.array([[0], [0]]), (1, 1))

    with pytest.raises(ValueError, match="spmv expects x to be 1- or 2-D"):
        spmv(matrix, jnp.ones((1, 1, 1)))
