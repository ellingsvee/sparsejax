from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from sparsejax.backends import (
    _cusparse_lowering,
    cholmod_backend,
    cudss_backend,
    cudss_ffi_backend,
    select_backend,
    scipy_backend,
    stiles_backend,
)
from sparsejax.backends._common import (
    BackendExecutionError,
    BackendModule,
    CallbackResult,
    MatrixType,
)


def test_backend_modules_implement_common_contract():
    modules = (
        scipy_backend,
        cholmod_backend,
        cudss_backend,
        cudss_ffi_backend,
        stiles_backend,
    )

    assert all(isinstance(module, BackendModule) for module in modules)


@pytest.mark.parametrize(
    "module",
    (
        scipy_backend,
        cholmod_backend,
        cudss_backend,
        cudss_ffi_backend,
        stiles_backend,
    ),
)
def test_backends_reject_unsupported_solve_methods(module):
    data = jnp.asarray([1.0])
    indices = np.asarray([[0], [0]], dtype=np.int32)

    with pytest.raises(ValueError, match="does not support method 'invalid'"):
        module.solve(data, indices, (1, 1), data, method="invalid")


def test_callback_result_normalizes_shape_and_dtype():
    result = CallbackResult((2, 1), np.dtype(np.float32))

    normalized = result.normalize(np.asarray([1.0, 2.0], dtype=np.float64))

    assert normalized.shape == (2, 1)
    assert normalized.dtype == np.float32


def test_scipy_cg_failure_reports_solver_status(monkeypatch):
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    monkeypatch.setattr(
        spla,
        "cg",
        lambda matrix, rhs: (np.zeros_like(rhs), 4),
    )

    with pytest.raises(BackendExecutionError, match="did not converge.*status 4"):
        scipy_backend._solve_cg(sp.eye(2), np.ones(2))


def test_scipy_factor_logdet_accounts_for_permutations():
    matrix = np.asarray([[4.0, 1.0], [1.0, 3.0]])
    rows, cols = np.nonzero(matrix)
    indices = np.stack([rows, cols])
    factor = scipy_backend._factorize(matrix[rows, cols], indices, matrix.shape)

    actual = scipy_backend._factor_logdet(factor)

    np.testing.assert_allclose(actual, np.linalg.slogdet(matrix)[1])


def test_scipy_factor_logdet_rejects_negative_determinant():
    factor = SimpleNamespace(
        U=SimpleNamespace(diagonal=lambda: np.asarray([-1.0, 1.0])),
        perm_r=np.asarray([0, 1]),
        perm_c=np.asarray([0, 1]),
    )

    with pytest.raises(BackendExecutionError, match="positive determinant"):
        scipy_backend._factor_logdet(factor)


def test_cudss_ffi_config_rejects_invalid_environment(monkeypatch):
    monkeypatch.setenv("SPARSEJAX_CUDSS_SOLVE_ALG", "invalid")

    with pytest.raises(ValueError, match="SPARSEJAX_CUDSS_SOLVE_ALG.*integer"):
        cudss_ffi_backend._CudssConfig.from_environment()


def test_cudss_ffi_preparation_uses_upper_triangle_for_spd():
    indices = np.asarray(
        [[0, 0, 1, 1], [0, 1, 0, 1]],
        dtype=np.int32,
    )
    data = jnp.asarray([1.0, 2.0, 99.0, 3.0])

    prepared = cudss_ffi_backend._prepare_matrix(
        data,
        indices,
        (2, 2),
        MatrixType.SPD,
        np.dtype(np.float32),
    )

    np.testing.assert_array_equal(prepared.data, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(prepared.row_ptr, [0, 2, 3])


def test_gpu_auto_selection_requires_cudss_ffi(monkeypatch):
    monkeypatch.setattr(
        "sparsejax.backends.backend_status",
        lambda name: SimpleNamespace(
            available=False, reason="native extension missing"
        ),
    )

    with pytest.raises(
        RuntimeError,
        match="automatic GPU backend selection requires 'cudss_ffi'.*backend='cudss'",
    ):
        select_backend("gpu")


def test_cusparse_lowering_promotes_mixed_value_dtypes():
    result = _cusparse_lowering.csr_matvec(
        jnp.asarray([2.0], dtype=jnp.float32),
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([0, 1], dtype=jnp.int32),
        jnp.asarray([3.0], dtype=jnp.float64),
        shape=(1, 1),
    )

    assert result.dtype == jnp.float64
    np.testing.assert_array_equal(result, [6.0])
