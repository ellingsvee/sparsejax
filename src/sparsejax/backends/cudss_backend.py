from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ._common import (
    BackendExecutionError,
    BackendUnavailableError,
    CallbackResult,
    MatrixType,
    require_method,
    require_square,
)


@dataclass(frozen=True, slots=True)
class _NvmathApi:
    direct_solver: Any
    matrix_types: Any
    cupy: Any
    sparse: Any


_LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _require_nvmath() -> _NvmathApi:
    try:
        import cupy
        import cupyx.scipy.sparse
        from nvmath.sparse.advanced import DirectSolverMatrixType, direct_solver
    except ImportError as error:
        raise BackendUnavailableError(
            "cudss requires nvmath-python and cupy; install sparsejax with the cuda extra"
        ) from error
    return _NvmathApi(
        direct_solver,
        DirectSolverMatrixType,
        cupy,
        cupyx.scipy.sparse,
    )


def _matrix_type_option(api: _NvmathApi, matrix_type: MatrixType) -> dict[str, Any]:
    return {"sparse_system_type": getattr(api.matrix_types, matrix_type.name)}


def _gpu_matrix(
    api: _NvmathApi,
    data,
    indices: np.ndarray,
    shape: tuple[int, int],
):
    return api.sparse.coo_matrix(
        (
            api.cupy.asarray(data),
            (
                api.cupy.asarray(indices[0], dtype=api.cupy.int32),
                api.cupy.asarray(indices[1], dtype=api.cupy.int32),
            ),
        ),
        shape=shape,
    ).tocsr()


def _solve_host(
    data,
    rhs,
    indices: np.ndarray,
    shape: tuple[int, int],
    matrix_type: MatrixType,
) -> np.ndarray:
    require_square(shape, "cudss")
    api = _require_nvmath()
    matrix = _gpu_matrix(api, data, indices, shape)
    rhs_array = np.asarray(rhs)
    if rhs_array.ndim == 2:
        rhs_array = np.asfortranarray(rhs_array)
    try:
        solution = api.direct_solver(
            matrix,
            api.cupy.asarray(rhs_array),
            options=_matrix_type_option(api, matrix_type),
        )
        return api.cupy.asnumpy(api.cupy.asarray(solution))
    except Exception as error:
        raise BackendExecutionError(f"cudss solve failed: {error}") from error


def _solve(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
    b: jax.Array,
    matrix_type: MatrixType,
) -> jax.Array:
    result = CallbackResult(b.shape, np.dtype(jnp.result_type(data.dtype, b.dtype)))

    def host(data_host, rhs_host):
        return result.normalize(
            _solve_host(data_host, rhs_host, indices, shape, matrix_type)
        )

    return jax.pure_callback(host, result.descriptor, data, b)


def solve(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
    b: jax.Array,
    *,
    method: str = "lu",
) -> jax.Array:
    require_method(method, ("lu",), "cudss")
    return _solve(data, indices, shape, b, MatrixType.GENERAL)


def cholesky_solve(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
    b: jax.Array,
) -> jax.Array:
    return _solve(data, indices, shape, b, MatrixType.SPD)


def logdet(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
) -> jax.Array:
    from .cholmod_backend import logdet as cpu_logdet

    return cpu_logdet(data, indices, shape)


def cholesky_solve_and_logdet(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
    b: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    return cholesky_solve(data, indices, shape, b), logdet(data, indices, shape)


def build_factor(
    data: np.ndarray,
    indices: np.ndarray,
    shape: tuple[int, int],
):
    from sparsejax.ops.cholesky import CholeskyFactor

    require_square(shape, "cudss")
    api = _require_nvmath()
    data_array = np.asarray(data)
    matrix = _gpu_matrix(api, data_array, indices, shape)
    options = _matrix_type_option(api, MatrixType.SPD)

    def solve_rhs(b):
        try:
            solution = api.direct_solver(
                matrix,
                api.cupy.asarray(np.asarray(b)),
                options=options,
            )
            return jnp.asarray(api.cupy.asnumpy(api.cupy.asarray(solution)))
        except Exception as error:
            raise BackendExecutionError(
                f"cudss factor solve failed: {error}"
            ) from error

    from .cholmod_backend import build_factor as cpu_build_factor

    try:
        determinant = cpu_build_factor(data_array, indices, shape).logdet
    except (BackendUnavailableError, ImportError) as error:
        _LOGGER.info("cudss factor logdet is unavailable: %s", error)
        determinant = None
    return CholeskyFactor(solve_fn=solve_rhs, logdet_val=determinant)


def spspmm(
    a_data,
    a_row,
    a_col,
    a_shape: tuple[int, int],
    b_data,
    b_row,
    b_col,
    b_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    api = _require_nvmath()
    a_indices = np.stack([a_row, a_col])
    b_indices = np.stack([b_row, b_col])
    try:
        left = _gpu_matrix(api, np.asarray(a_data), a_indices, a_shape)
        right = _gpu_matrix(api, np.asarray(b_data), b_indices, b_shape)
        result = (left @ right).tocoo()
        return (
            api.cupy.asnumpy(result.data),
            api.cupy.asnumpy(result.row).astype(np.int32, copy=False),
            api.cupy.asnumpy(result.col).astype(np.int32, copy=False),
            (a_shape[0], b_shape[1]),
        )
    except Exception as error:
        raise BackendExecutionError(
            f"cudss sparse multiplication failed: {error}"
        ) from error
