from __future__ import annotations

import gc

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

from sparsejax.linalg import _native as native
from helpers import as_matrix, laplacian_2d, random_spd

pytestmark = pytest.mark.skipif(
    not native.available(), reason="native extension missing"
)

CASES = {
    "tiny": lambda: sp.csr_array(np.array([[4.0]])),
    "random": lambda: random_spd(80, 0.05, 0),
    "laplacian": lambda: laplacian_2d(15),
}
TOL = {jnp.float64: 1e-9, jnp.float32: 2e-3}


def _gpu_available() -> bool:
    try:
        return native.has_cuda() and len(jax.devices("gpu")) > 0
    except RuntimeError:
        return False


def _cpu(x: np.ndarray, dtype) -> jax.Array:
    return jax.device_put(jnp.asarray(x, dtype), jax.devices("cpu")[0])


def _reference(a: sp.csr_array) -> tuple[np.ndarray, float, np.ndarray]:
    dense = a.toarray()
    return dense, np.linalg.slogdet(dense)[1], np.linalg.inv(dense)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("case", sorted(CASES))
def test_cholmod_matches_dense(case: str, dtype) -> None:
    a = CASES[case]()
    m = as_matrix(a)
    dense, logdet, inverse = _reference(a)
    sym = native.symbolic(m.pattern)
    values = _cpu(np.asarray(m.values), dtype)
    b = np.random.default_rng(1).standard_normal((a.shape[0], 3))
    lx = native.chol_factor(values, sym)
    tol = TOL[dtype]
    np.testing.assert_allclose(native.chol_logdet(lx, sym), logdet, rtol=tol)
    np.testing.assert_allclose(
        native.chol_solve(lx, _cpu(b, dtype), sym),
        np.linalg.solve(dense, b),
        rtol=tol,
        atol=tol,
    )
    np.testing.assert_allclose(
        native.chol_selinv(lx, sym),
        inverse[m.pattern.rows, m.pattern.cols],
        rtol=tol,
        atol=tol,
    )


def test_cholmod_batched_and_vmapped() -> None:
    a = random_spd(60, 0.08, 3)
    m = as_matrix(a)
    sym = native.symbolic(m.pattern)
    scales = np.array([1.0, 2.0, 5.0])
    values = _cpu(scales[:, None] * np.asarray(m.values)[None], jnp.float64)
    expected = np.linalg.slogdet(a.toarray())[1] + a.shape[0] * np.log(scales)
    batched = native.chol_logdet(native.chol_factor(values, sym), sym)
    mapped = jax.vmap(lambda v: native.chol_logdet(native.chol_factor(v, sym), sym))(
        values
    )
    np.testing.assert_allclose(batched, expected, rtol=1e-10)
    np.testing.assert_allclose(mapped, expected, rtol=1e-10)


def test_cholmod_not_positive_definite_gives_nan() -> None:
    a = sp.csr_array(np.array([[1.0, 2.0], [2.0, 1.0]]))
    m = as_matrix(a)
    sym = native.symbolic(m.pattern)
    lx = native.chol_factor(_cpu(np.asarray(m.values), jnp.float64), sym)
    assert np.isnan(native.chol_logdet(lx, sym))


def test_symbolic_is_cached_per_pattern_and_ordering() -> None:
    m = as_matrix(laplacian_2d(6))
    first = native.symbolic(m.pattern)
    assert native.symbolic(m.pattern) is first
    natural = native.symbolic(m.pattern, ordering=0)
    assert natural is not first
    assert natural.ordering != first.ordering
    with pytest.raises(ValueError, match="symmetric"):
        native.symbolic(as_matrix(sp.csr_array(np.triu(np.ones((3, 3))))).pattern)


gpu = pytest.mark.skipif(not _gpu_available(), reason="no CUDA device")


def _cudss_program(m, config: native.CudssConfig):
    upper = m.pattern.upper_positions
    pattern = m.pattern.select(upper)
    indptr = jnp.asarray(pattern.indptr, jnp.int32)
    indices = jnp.asarray(pattern.indices, jnp.int32)
    sym = native.symbolic(m.pattern)

    def run(values, b):
        token = native.cudss_factor(indptr, indices, values[..., upper], config)
        x = native.cudss_solve(indptr, indices, values[..., upper], token, b, config)
        logdet = native.cudss_logdet(indptr, indices, values[..., upper], token, config)
        return x, logdet, native.cudss_selinv(values, sym)

    return jax.jit(run)


@gpu
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("case", sorted(CASES))
def test_cudss_matches_dense(case: str, dtype) -> None:
    a = CASES[case]()
    m = as_matrix(a)
    dense, logdet, inverse = _reference(a)
    b = np.random.default_rng(2).standard_normal((a.shape[0], 2))
    run = _cudss_program(m, native.CudssConfig())
    x, ld, sigma = run(jnp.asarray(m.values, dtype), jnp.asarray(b, dtype))
    tol = TOL[dtype]
    np.testing.assert_allclose(ld, logdet, rtol=tol)
    np.testing.assert_allclose(x, np.linalg.solve(dense, b), rtol=tol, atol=tol)
    np.testing.assert_allclose(
        sigma, inverse[m.pattern.rows, m.pattern.cols], rtol=tol, atol=tol
    )


@gpu
def test_cudss_vmap_over_values_and_rhs() -> None:
    a = laplacian_2d(10)
    m = as_matrix(a)
    dense, logdet, _ = _reference(a)
    run = _cudss_program(m, native.CudssConfig())
    values = jnp.asarray(m.values)
    b = jnp.ones((a.shape[0], 1))
    scales = jnp.array([1.0, 3.0])
    x, ld, _ = jax.vmap(run, in_axes=(0, None))(scales[:, None] * values[None], b)
    np.testing.assert_allclose(ld, logdet + a.shape[0] * np.log(scales), rtol=1e-10)
    np.testing.assert_allclose(x[1], np.linalg.solve(3 * dense, b), atol=1e-10)
    x, ld, _ = jax.vmap(run, in_axes=(None, 0))(values, jnp.stack([b, 2 * b]))
    np.testing.assert_allclose(ld, [logdet, logdet], rtol=1e-10)
    np.testing.assert_allclose(x[1], np.linalg.solve(dense, 2 * b), atol=1e-10)


@gpu
def test_cudss_refactorizes_inside_scan() -> None:
    a = random_spd(50, 0.1, 4)
    m = as_matrix(a)
    _, logdet, _ = _reference(a)
    config = native.CudssConfig()
    upper = m.pattern.upper_positions
    pattern = m.pattern.select(upper)
    indptr = jnp.asarray(pattern.indptr, jnp.int32)
    indices = jnp.asarray(pattern.indices, jnp.int32)
    values = jnp.asarray(m.values)

    def body(total, t):
        token = native.cudss_factor(indptr, indices, t * values[upper], config)
        logdet = native.cudss_logdet(indptr, indices, t * values[upper], token, config)
        return total + logdet, None

    scales = jnp.arange(1.0, 5.0)
    total, _ = jax.jit(lambda: jax.lax.scan(body, 0.0, scales))()
    expected = 4 * logdet + a.shape[0] * np.log(np.arange(1.0, 5.0)).sum()
    np.testing.assert_allclose(total, expected, rtol=1e-10)
    jax.clear_caches()
    gc.collect()


@gpu
def test_cudss_stale_token_refactorizes() -> None:
    a = laplacian_2d(8)
    m = as_matrix(a)
    _, logdet, _ = _reference(a)
    config = native.CudssConfig()
    upper = m.pattern.upper_positions
    pattern = m.pattern.select(upper)
    indptr = jnp.asarray(pattern.indptr, jnp.int32)
    indices = jnp.asarray(pattern.indices, jnp.int32)
    values = jnp.asarray(m.values)[upper]
    factor = jax.jit(lambda v: native.cudss_factor(indptr, indices, v, config))
    measure = jax.jit(lambda v, t: native.cudss_logdet(indptr, indices, v, t, config))
    first = factor(values)
    second = factor(2 * values)
    np.testing.assert_allclose(measure(values, first), logdet, rtol=1e-10)
    np.testing.assert_allclose(
        measure(2 * values, second), logdet + a.shape[0] * np.log(2), rtol=1e-10
    )
