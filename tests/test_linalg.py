from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp
from helpers import as_matrix, laplacian_2d, random_spd
from jax.test_util import check_grads

import sparsejax as sj
from sparsejax.linalg import _native as native

pytestmark = pytest.mark.skipif(
    not native.available(), reason="native extension missing"
)


def _platforms() -> list[str]:
    platforms = ["cpu"]
    try:
        if native.has_cuda() and jax.devices("gpu"):
            platforms.append("gpu")
    except RuntimeError:
        pass
    return platforms


@pytest.fixture(params=_platforms())
def platform(request):
    with jax.default_device(jax.devices(request.param)[0]):
        yield request.param


def _matrix(dtype=jnp.float64) -> tuple[sj.SparseMatrix, np.ndarray]:
    a = random_spd(40, 0.08, 7)
    m = as_matrix(a)
    return sj.SparseMatrix(jnp.asarray(m.values, dtype), m.pattern), a.toarray()


def _dense_symmetric(m: sj.SparseMatrix) -> jax.Array:
    d = m.todense()
    return 0.5 * (d + jnp.swapaxes(d, -1, -2))


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_factor_matches_dense(platform: str, dtype) -> None:
    m, dense = _matrix(dtype)
    f = sj.factor(m)
    assert f.plan.platform == platform
    tol = 1e-9 if dtype == jnp.float64 else 2e-3
    b = np.random.default_rng(0).standard_normal((40, 3))
    inverse = np.linalg.inv(dense)
    np.testing.assert_allclose(f.logdet(), np.linalg.slogdet(dense)[1], rtol=tol)
    np.testing.assert_allclose(
        f.solve(b[:, 0]), np.linalg.solve(dense, b[:, 0]), rtol=tol, atol=tol
    )
    np.testing.assert_allclose(
        f.solve(b), np.linalg.solve(dense, b), rtol=tol, atol=tol
    )
    np.testing.assert_allclose(
        f.selected_inverse().values,
        inverse[m.pattern.rows, m.pattern.cols],
        rtol=tol,
        atol=tol,
    )
    np.testing.assert_allclose(f.diag_inverse(), np.diag(inverse), rtol=tol, atol=tol)


def test_nonsymmetric_input_uses_symmetric_part(platform: str) -> None:
    a = random_spd(30, 0.1, 1).toarray()
    a[0, 5] += 0.3
    m = sj.from_dense(jnp.asarray(a))
    sym = 0.5 * (a + a.T)
    b = np.ones(30)
    np.testing.assert_allclose(sj.solve(m, b), np.linalg.solve(sym, b), atol=1e-10)
    np.testing.assert_allclose(sj.logdet(m), np.linalg.slogdet(sym)[1], rtol=1e-10)


def test_not_positive_definite_logdet_is_nan(platform: str) -> None:
    m = sj.from_dense(jnp.array([[1.0, 2.0], [2.0, 1.0]]))
    assert np.isnan(sj.logdet(m))


def test_gradients_match_dense(platform: str) -> None:
    m, _ = _matrix()
    b = jnp.asarray(np.random.default_rng(3).standard_normal(40))

    def sparse_loss(values, b):
        f = sj.factor(m.with_values(values))
        x = f.solve(b)
        return f.logdet() + jnp.sum(x**2) + jnp.sum(x * b)

    def dense_loss(values, b):
        d = _dense_symmetric(m.with_values(values))
        x = jnp.linalg.solve(d, b)
        return jnp.linalg.slogdet(d)[1] + jnp.sum(x**2) + jnp.sum(x * b)

    got = jax.jit(jax.grad(sparse_loss, argnums=(0, 1)))(m.values, b)
    want = jax.grad(dense_loss, argnums=(0, 1))(m.values, b)
    for g, w in zip(got, want):
        np.testing.assert_allclose(g, w, rtol=1e-8, atol=1e-10)


def test_check_grads(platform: str) -> None:
    m, _ = _matrix()
    b = jnp.ones(40)
    check_grads(
        lambda v: sj.logdet(m.with_values(v)),
        (m.values,),
        order=1,
        modes=["fwd", "rev"],
    )
    check_grads(
        lambda v, b: sj.solve(m.with_values(v), b),
        (m.values, b),
        order=2,
        modes=["fwd", "rev"],
    )


def test_explicit_batch_and_vmap(platform: str) -> None:
    m, dense = _matrix()
    scales = jnp.array([1.0, 2.0, 4.0])
    values = scales[:, None] * m.values[None]
    expected = np.linalg.slogdet(dense)[1] + 40 * np.log(np.asarray(scales))
    batched = sj.factor(m.with_values(values))
    np.testing.assert_allclose(batched.logdet(), expected, rtol=1e-10)
    b = jnp.ones((3, 40))
    np.testing.assert_allclose(
        batched.solve(b)[1], np.linalg.solve(2 * dense, np.ones(40)), atol=1e-10
    )
    mapped = jax.jit(jax.vmap(lambda v: sj.logdet(m.with_values(v))))(values)
    np.testing.assert_allclose(mapped, expected, rtol=1e-10)
    rhs = jnp.stack([jnp.ones(40), 2 * jnp.ones(40)])
    x = jax.vmap(lambda r: sj.solve(m, r))(rhs)
    np.testing.assert_allclose(
        x[1], np.linalg.solve(dense, 2 * np.ones(40)), atol=1e-10
    )
    grads = jax.vmap(jax.grad(lambda v: sj.logdet(m.with_values(v))))(values)
    assert grads.shape == values.shape


def test_one_factorization_per_factor(platform: str) -> None:
    m, _ = _matrix()

    def run(values, b):
        f = sj.factor(m.with_values(values))
        return f.logdet(), f.solve(b), f.solve(2 * b)

    text = jax.jit(run).lower(m.values, jnp.ones(40)).as_text()
    assert text.count("_factor") == 1


def test_scan_with_gradient(platform: str) -> None:
    m, dense = _matrix()
    scales = jnp.arange(1.0, 5.0)

    def loss(values):
        def body(total, t):
            f = sj.factor(m.with_values(t * values))
            return total + f.logdet() + f.solve(jnp.ones(40)).sum(), None

        return jax.lax.scan(body, 0.0, scales)[0]

    def dense_loss(values):
        d = _dense_symmetric(m.with_values(values))
        out = 0.0
        for t in np.arange(1.0, 5.0):
            out += (
                jnp.linalg.slogdet(t * d)[1]
                + jnp.linalg.solve(t * d, jnp.ones(40)).sum()
            )
        return out

    np.testing.assert_allclose(
        jax.jit(loss)(m.values), dense_loss(m.values), rtol=1e-10
    )
    np.testing.assert_allclose(
        jax.jit(jax.grad(loss))(m.values),
        jax.grad(dense_loss)(m.values),
        rtol=1e-8,
        atol=1e-10,
    )


def test_factor_survives_jit_boundaries(platform: str) -> None:
    m, dense = _matrix()
    make = jax.jit(lambda v: sj.factor(m.with_values(v)))
    first = make(m.values)
    second = make(3 * m.values)
    use = jax.jit(lambda f: f.logdet())
    logdet = np.linalg.slogdet(dense)[1]
    np.testing.assert_allclose(use(first), logdet, rtol=1e-10)
    np.testing.assert_allclose(use(second), logdet + 40 * np.log(3), rtol=1e-10)
    np.testing.assert_allclose(
        first.solve(jnp.ones(40)), np.linalg.solve(dense, np.ones(40)), atol=1e-10
    )


@pytest.mark.parametrize("ordering", ["natural", "amd", "metis", "nesdis"])
def test_orderings_agree(platform: str, ordering: str) -> None:
    m = as_matrix(laplacian_2d(12))
    options = sj.SolverOptions(ordering=ordering)
    expected = np.linalg.slogdet(m.todense())[1]
    f = sj.factor(m, options=options)
    np.testing.assert_allclose(f.logdet(), expected, rtol=1e-10)
    np.testing.assert_allclose(
        f.diag_inverse(), np.diag(np.linalg.inv(m.todense())), rtol=1e-9
    )


def test_platform_override_and_errors() -> None:
    m = as_matrix(sp.csr_array(np.eye(3) * 2.0))
    f = sj.factor(m, options=sj.SolverOptions(platform="cpu"))
    assert f.plan.platform == "cpu"
    with pytest.raises(NotImplementedError):
        sj.factor(m, assume="symmetric")
    with pytest.raises(ValueError):
        sj.factor(as_matrix(sp.csr_array(np.ones((2, 3)))))
    with pytest.raises(ValueError):
        f.solve(jnp.ones(4))
