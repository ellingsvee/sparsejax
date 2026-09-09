from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from sparsejax import (
    SparseMatrix,
    backends,
    cholesky_solve,
    cholesky_solve_and_logdet,
    cholesky_factor,
    logdet,
)

from setup import (
    AVAILABLE_SPD_BACKENDS,
    ATOL,
    _device_for,
    _make_spd,
    _dense_to_sparse,
    _put,
)


def _dense_from_upper_flat(flat, shape):
    upper = jnp.triu(flat.reshape(shape))
    return upper + jnp.triu(upper, 1).T


@pytest.mark.parametrize("backend", AVAILABLE_SPD_BACKENDS)
class TestCholeskySolve:
    def test_forward(self, backend):
        device = _device_for(backend)
        A_dense = _make_spd(8)
        A = _dense_to_sparse(A_dense, device)
        b = _put(np.arange(1.0, 9.0), device)
        x = cholesky_solve(A, b, backend=backend)
        np.testing.assert_allclose(
            np.asarray(x),
            np.linalg.solve(A_dense, np.asarray(b)),
            atol=ATOL,
        )

    def test_grad(self, backend):
        device = _device_for(backend)
        A_dense = _make_spd(5)
        rows, cols = np.nonzero(np.ones_like(A_dense))
        indices = np.stack([rows, cols]).astype(np.int32)
        data = jax.device_put(jnp.asarray(A_dense[rows, cols]), device)
        b = jax.device_put(jnp.array([1.0, -0.5, 0.25, 2.0, 0.75]), device)

        def loss_sparse(d, b):
            A = SparseMatrix(data=d, indices=indices, shape=A_dense.shape)
            return jnp.sum(cholesky_solve(A, b, backend=backend) ** 2)

        def loss_dense(flat, b):
            return jnp.sum(
                jnp.linalg.solve(_dense_from_upper_flat(flat, A_dense.shape), b) ** 2
            )

        g_sp = jax.grad(loss_sparse, argnums=(0, 1))(data, b)
        g_de = jax.grad(loss_dense, argnums=(0, 1))(data, b)
        np.testing.assert_allclose(np.asarray(g_sp[0]), np.asarray(g_de[0]), atol=ATOL)
        np.testing.assert_allclose(np.asarray(g_sp[1]), np.asarray(g_de[1]), atol=ATOL)

    def test_jit(self, backend):
        device = _device_for(backend)
        A_dense = _make_spd(6, seed=3)
        A = _dense_to_sparse(A_dense, device)
        b = _put(np.ones(6), device)

        @jax.jit
        def fn(data, b):
            A2 = SparseMatrix(data=data, indices=A.indices, shape=A.shape)
            return cholesky_solve(A2, b, backend=backend)

        x = fn(A.data, b)
        np.testing.assert_allclose(
            np.asarray(x),
            np.linalg.solve(A_dense, np.asarray(b)),
            atol=ATOL,
        )


@pytest.mark.parametrize("backend", AVAILABLE_SPD_BACKENDS)
def test_cholesky_factor_reuse(backend):
    device = _device_for(backend)
    A_dense = _make_spd(7, seed=2)
    A = _dense_to_sparse(A_dense, device)
    factor = cholesky_factor(A, backend=backend)
    b1 = _put(np.arange(1.0, 8.0), device)
    b2 = _put(np.linspace(-1, 1, 7), device)
    x1 = factor(b1)
    x2 = factor(b2)
    np.testing.assert_allclose(
        np.asarray(x1), np.linalg.solve(A_dense, np.asarray(b1)), atol=ATOL
    )
    np.testing.assert_allclose(
        np.asarray(x2), np.linalg.solve(A_dense, np.asarray(b2)), atol=ATOL
    )


@pytest.mark.skipif(
    not backends.is_available("stiles"), reason="stiles backend unavailable"
)
def test_stiles_reuses_symbolic_factorization_for_new_values():
    from sparsejax.backends import stiles_backend

    A_dense = _make_spd(7, seed=15)
    A = _dense_to_sparse(A_dense, _device_for("stiles"))
    b = jnp.arange(1.0, 8.0)
    x1 = np.asarray(cholesky_solve(A, b, backend="stiles"))
    entry = stiles_backend._CACHE
    assert entry is not None
    solver = entry.solver

    A2 = A.structure.with_data(A.data * 1.5)
    x2 = cholesky_solve(A2, b, backend="stiles")

    entry = stiles_backend._CACHE
    assert entry is not None
    assert entry.solver is solver
    np.testing.assert_allclose(x1, np.linalg.solve(A_dense, np.asarray(b)))
    np.testing.assert_allclose(
        np.asarray(x2), np.linalg.solve(1.5 * A_dense, np.asarray(b))
    )


@pytest.mark.parametrize("backend", AVAILABLE_SPD_BACKENDS)
class TestCholeskySolveAndLogdet:
    def test_forward(self, backend):
        device = _device_for(backend)
        A_dense = _make_spd(6, seed=8)
        A = _dense_to_sparse(A_dense, device)
        b = _put(np.arange(1.0, 7.0), device)
        x, ld = cholesky_solve_and_logdet(A, b, backend=backend)
        np.testing.assert_allclose(
            np.asarray(x), np.linalg.solve(A_dense, np.asarray(b)), atol=ATOL
        )
        np.testing.assert_allclose(float(ld), np.linalg.slogdet(A_dense)[1], atol=ATOL)

    def test_grad_matches_dense(self, backend):
        device = _device_for(backend)
        A_dense = _make_spd(5, seed=9)
        rows, cols = np.nonzero(np.ones_like(A_dense))
        indices = np.stack([rows, cols]).astype(np.int32)
        data = jax.device_put(jnp.asarray(A_dense[rows, cols]), device)
        b = jax.device_put(jnp.array([1.0, -0.5, 0.25, 2.0, 0.75]), device)

        def loss_sparse(d, b):
            A = SparseMatrix(data=d, indices=indices, shape=A_dense.shape)
            x, ld = cholesky_solve_and_logdet(A, b, backend=backend)
            return jnp.sum(x**2) + 0.3 * ld

        def loss_dense(flat, b):
            mat = _dense_from_upper_flat(flat, A_dense.shape)
            x = jnp.linalg.solve(mat, b)
            _, ld = jnp.linalg.slogdet(mat)
            return jnp.sum(x**2) + 0.3 * ld

        g_sp = jax.grad(loss_sparse, argnums=(0, 1))(data, b)
        g_de = jax.grad(loss_dense, argnums=(0, 1))(data, b)
        np.testing.assert_allclose(np.asarray(g_sp[0]), np.asarray(g_de[0]), atol=ATOL)
        np.testing.assert_allclose(np.asarray(g_sp[1]), np.asarray(g_de[1]), atol=ATOL)


@pytest.mark.parametrize("backend", AVAILABLE_SPD_BACKENDS)
class TestLogdet:
    def test_forward(self, backend):
        device = _device_for(backend)
        A_dense = _make_spd(6)
        A = _dense_to_sparse(A_dense, device)
        ld = logdet(A, backend=backend)
        ref = np.linalg.slogdet(A_dense)[1]
        np.testing.assert_allclose(float(ld), ref, atol=ATOL)

    def test_grad(self, backend):
        device = _device_for(backend)
        A_dense = _make_spd(5, seed=4)
        rows, cols = np.nonzero(np.ones_like(A_dense))
        indices = np.stack([rows, cols]).astype(np.int32)
        data = jax.device_put(jnp.asarray(A_dense[rows, cols]), device)

        @jax.jit
        def fn(d):
            A = SparseMatrix(data=d, indices=indices, shape=A_dense.shape)
            return logdet(A, backend=backend)

        @jax.jit
        def fn_dense(flat):
            _, ld = jnp.linalg.slogdet(_dense_from_upper_flat(flat, A_dense.shape))
            return ld

        g_sp = jax.grad(fn)(data)
        g_de = jax.grad(fn_dense)(data)
        np.testing.assert_allclose(np.asarray(g_sp), np.asarray(g_de), atol=ATOL)


@pytest.mark.skipif(
    not backends.is_available("cholmod_takahashi"),
    reason="cholmod_takahashi backend unavailable",
)
def test_logdet_takahashi_grad_matches_cholmod_on_sparse_pattern():
    n = 8
    diag = 4.0 * np.ones(n)
    off = -1.0 * np.ones(n - 1)
    A_dense = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    rows, cols = np.nonzero(A_dense)
    indices = np.stack([rows, cols]).astype(np.int32)
    data = jnp.asarray(A_dense[rows, cols])

    @jax.jit
    def grad_takahashi(d):
        A = SparseMatrix(data=d, indices=indices, shape=A_dense.shape)
        structure = A.structure
        return jax.grad(
            lambda vals: logdet(structure.with_data(vals), backend="cholmod_takahashi")
        )(d)

    @jax.jit
    def grad_cholmod(d):
        A = SparseMatrix(data=d, indices=indices, shape=A_dense.shape)
        structure = A.structure
        return jax.grad(
            lambda vals: logdet(structure.with_data(vals), backend="cholmod")
        )(d)

    g_takahashi = grad_takahashi(data)
    g_cholmod = grad_cholmod(data)
    np.testing.assert_allclose(
        np.asarray(g_takahashi), np.asarray(g_cholmod), atol=ATOL
    )


@pytest.mark.parametrize("backend", AVAILABLE_SPD_BACKENDS)
def test_spd_backends_use_upper_triangle_only(backend):
    device = _device_for(backend)
    A_dense = _make_spd(5, seed=12)
    upper = np.triu(A_dense)
    rows, cols = np.nonzero(np.ones_like(A_dense))
    data_values = upper[rows, cols]
    # Poison ignored lower-triangle entries. If a backend accidentally treats
    # the input as a full unsymmetric matrix, the solve will no longer match.
    data_values[rows > cols] = 1e6
    indices = np.stack([rows, cols]).astype(np.int32)
    data = jax.device_put(jnp.asarray(data_values), device)
    b_np = np.linspace(-1.0, 1.0, 5)
    b = _put(b_np, device)
    A = SparseMatrix(data=data, indices=indices, shape=A_dense.shape)

    x = cholesky_solve(A, b, backend=backend)
    np.testing.assert_allclose(np.asarray(x), np.linalg.solve(A_dense, b_np), atol=ATOL)


@pytest.mark.skipif(
    not backends.is_available("cudss_ffi"),
    reason="cudss_ffi backend unavailable",
)
def test_cudss_ffi_float32_solve_preserves_dtype():
    device = _device_for("cudss_ffi")
    A_dense = _make_spd(6, seed=13).astype(np.float32)
    A = _dense_to_sparse(A_dense, device)
    A = SparseMatrix(A.data.astype(jnp.float32), indices=A.indices, shape=A.shape)
    b = jax.device_put(jnp.linspace(-1.0, 1.0, 6, dtype=jnp.float32), device)

    x = cholesky_solve(A, b, backend="cudss_ffi")
    assert x.dtype == jnp.float32
    np.testing.assert_allclose(
        np.asarray(x),
        np.linalg.solve(A_dense.astype(np.float64), np.asarray(b).astype(np.float64)),
        rtol=5e-4,
        atol=5e-4,
    )
