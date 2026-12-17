import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

import sparsejax as sj
from helpers import as_matrix, random_sparse


@pytest.fixture
def a() -> sj.SparseMatrix:
    return as_matrix(random_sparse(30, 20, 0.15, 0))


@pytest.fixture
def b() -> sj.SparseMatrix:
    return as_matrix(random_sparse(30, 20, 0.15, 1))


def test_matmul_vector_and_matrix(a: sj.SparseMatrix) -> None:
    x = jnp.linspace(-1.0, 1.0, 20)
    xm = jnp.stack([x, x**2], axis=1)
    np.testing.assert_allclose(a @ x, a.todense() @ x, atol=1e-12)
    np.testing.assert_allclose(a @ xm, a.todense() @ xm, atol=1e-12)
    np.testing.assert_allclose(jnp.ones(30) @ a, jnp.ones(30) @ a.todense(), atol=1e-12)


def test_matmul_grads(a: sj.SparseMatrix) -> None:
    x = jnp.linspace(-1.0, 1.0, 20)
    check_grads(lambda v, y: sj.matmul(a.with_values(v), y), (a.values, x), order=2)


def test_add_union(a: sj.SparseMatrix, b: sj.SparseMatrix) -> None:
    np.testing.assert_allclose((a + b).todense(), a.todense() + b.todense(), atol=1e-12)
    np.testing.assert_allclose((a - b).todense(), a.todense() - b.todense(), atol=1e-12)
    check_grads(
        lambda u, v: sj.add(a.with_values(u), b.with_values(v)).values,
        (a.values, b.values),
        order=1,
    )


def test_spspmm(a: sj.SparseMatrix, b: sj.SparseMatrix) -> None:
    c = a @ b.T
    np.testing.assert_allclose(c.todense(), a.todense() @ b.todense().T, atol=1e-12)
    check_grads(
        lambda u, v: (
            sj.spspmm(
                a.with_values(u), b.T.with_values(v[b.pattern.transpose_perm])
            ).values
        ),
        (a.values, b.values),
        order=1,
    )


def test_structural_helpers(a: sj.SparseMatrix) -> None:
    d = jnp.arange(1.0, 31.0)
    e = jnp.arange(1.0, 21.0)
    dense = a.todense()
    np.testing.assert_allclose(sj.scale_rows(a, d).todense(), d[:, None] * dense)
    np.testing.assert_allclose(sj.scale_cols(a, e).todense(), dense * e[None, :])
    np.testing.assert_allclose(sj.triu(a).todense(), jnp.triu(dense))
    np.testing.assert_allclose(sj.tril(a, -1).todense(), jnp.tril(dense, -1))
    np.testing.assert_allclose(sj.diagonal(a), jnp.diagonal(dense))
    s = as_matrix(random_sparse(10, 10, 0.3, 4))
    np.testing.assert_allclose(
        sj.symmetrize(s).todense(), 0.5 * (s.todense() + s.todense().T)
    )


def test_constructors() -> None:
    values = jnp.array([1.0, 2.0, 3.0])
    a = sj.from_coo(values, [0, 0, 1], [1, 1, 0], (2, 2))
    np.testing.assert_allclose(a.todense(), [[0.0, 3.0], [3.0, 0.0]])
    np.testing.assert_allclose(sj.eye(3).todense(), np.eye(3))
    np.testing.assert_allclose(
        sj.diag(jnp.arange(3.0)).todense(), np.diag(np.arange(3.0))
    )
    k = sj.bmat([[sj.eye(2), None], [a, 2.0 * sj.eye(2)]])
    expected = np.block([[np.eye(2), np.zeros((2, 2))], [a.todense(), 2 * np.eye(2)]])
    np.testing.assert_allclose(k.todense(), expected)


def test_jit_and_vmap(a: sj.SparseMatrix) -> None:
    x = jnp.ones(20)
    scales = jnp.arange(1.0, 4.0)
    out = jax.jit(jax.vmap(lambda s: (s * a) @ x))(scales)
    np.testing.assert_allclose(
        out, scales[:, None] * (a.todense() @ x)[None, :], atol=1e-12
    )
    batched = jax.vmap(lambda s: s * a)(scales)
    assert batched.values.shape == (3, a.nnz)
    np.testing.assert_allclose(batched.todense()[2], 3.0 * a.todense())
