import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sparsejax as sj


def test_from_coo_canonicalizes_and_maps_positions() -> None:
    row = np.array([2, 0, 1, 0, 2])
    col = np.array([1, 2, 0, 2, 1])
    pattern, positions = sj.Pattern.from_coo(row, col, (3, 3))
    assert pattern.nnz == 3
    np.testing.assert_array_equal(pattern.rows, [0, 1, 2])
    np.testing.assert_array_equal(pattern.cols, [2, 0, 1])
    np.testing.assert_array_equal(positions, [2, 0, 1, 0, 2])


def test_equal_patterns_are_interned() -> None:
    a, _ = sj.Pattern.from_coo([0, 1], [1, 0], (2, 2))
    b, _ = sj.Pattern.from_coo([1, 0], [0, 1], (2, 2))
    c, _ = sj.Pattern.from_coo([0, 1], [1, 0], (2, 3))
    assert a is b
    assert a == b and hash(a) == hash(b)
    assert a != c


def test_equal_patterns_do_not_retrace() -> None:
    traces = []

    @jax.jit
    def f(a: sj.SparseMatrix) -> jax.Array:
        traces.append(1)
        return a.values.sum()

    a = sj.from_coo(jnp.ones(2), [0, 1], [1, 0], (2, 2))
    b = sj.from_coo(jnp.ones(2), np.array([0, 1]), np.array([1, 0]), (2, 2))
    f(a)
    f(b)
    assert len(traces) == 1


def test_invalid_csr_rejected() -> None:
    with pytest.raises(ValueError):
        sj.Pattern.from_csr(np.array([0, 2]), np.array([1, 1]), (1, 2))
    with pytest.raises(ValueError):
        sj.Pattern.from_csr(np.array([0, 1]), np.array([3]), (1, 2))


def test_transpose_and_symmetry() -> None:
    dense = np.array([[1.0, 2.0, 0.0], [0.0, 3.0, 4.0]])
    a = sj.from_dense(dense)
    np.testing.assert_allclose(a.T.todense(), dense.T)
    assert a.pattern.transpose.transpose is a.pattern
    sym = sj.from_dense(dense[:, :2].T @ dense[:, :2] + np.eye(2))
    assert sym.pattern.is_symmetric
    assert not a.pattern.is_symmetric
