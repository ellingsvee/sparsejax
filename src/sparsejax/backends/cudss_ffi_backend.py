from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sparsejax._csr import coo_to_csr

from ._common import (
    BackendUnavailableError,
    MatrixType,
    require_method,
    require_square,
)


@dataclass(frozen=True, slots=True)
class _RegistrationState:
    solve: bool
    logdet: bool
    solve_logdet: bool
    error: str | None = None


@dataclass(frozen=True, slots=True)
class _CudssConfig:
    reordering_alg: np.int64
    factorization_alg: np.int64
    solve_alg: np.int64
    use_matching: np.int64
    host_nthreads: np.int64
    use_superpanels: np.int64

    @classmethod
    def from_environment(cls) -> _CudssConfig:
        return cls(
            _environment_int("SPARSEJAX_CUDSS_REORDERING_ALG"),
            _environment_int("SPARSEJAX_CUDSS_FACTORIZATION_ALG"),
            _environment_int("SPARSEJAX_CUDSS_SOLVE_ALG"),
            _environment_int("SPARSEJAX_CUDSS_USE_MATCHING"),
            _environment_int("SPARSEJAX_CUDSS_HOST_NTHREADS"),
            _environment_int("SPARSEJAX_CUDSS_USE_SUPERPANELS"),
        )

    def attributes(self) -> dict[str, np.int64]:
        return {
            "reordering_alg": self.reordering_alg,
            "factorization_alg": self.factorization_alg,
            "solve_alg": self.solve_alg,
            "use_matching": self.use_matching,
            "host_nthreads": self.host_nthreads,
            "use_superpanels": self.use_superpanels,
        }


@dataclass(frozen=True, slots=True)
class _PreparedMatrix:
    row_ptr: jax.Array
    col_idx: jax.Array
    data: jax.Array
    factor_token: np.int64
    dtype: np.dtype


_LOGGER = logging.getLogger(__name__)
_MATRIX_TYPE_CODES = {
    MatrixType.GENERAL: np.int64(0),
    MatrixType.SPD: np.int64(1),
    MatrixType.SYMMETRIC: np.int64(2),
}
_COL_MAJOR_2D = (1, 0)


def _register_pair(registrations: dict[str, Any], target: str) -> bool:
    capsule = registrations.get(target)
    if capsule is None:
        return False
    try:
        jax.ffi.register_ffi_target(target, capsule, platform="CUDA")
        float_capsule = registrations.get(f"{target}_f32")
        if float_capsule is not None:
            jax.ffi.register_ffi_target(f"{target}_f32", float_capsule, platform="CUDA")
    except Exception:
        _LOGGER.debug("failed to register CUDA FFI target %s", target, exc_info=True)
        return False
    return True


@lru_cache(maxsize=1)
def _registration_state() -> _RegistrationState:
    try:
        from sparsejax import backend as native  # ty: ignore[unresolved-import]

        registrations = native.registrations()
    except (ImportError, AttributeError) as error:
        return _RegistrationState(False, False, False, str(error))
    except Exception as error:
        _LOGGER.debug("failed to load cudss_ffi registrations", exc_info=True)
        return _RegistrationState(False, False, False, str(error))

    solve = _register_pair(registrations, "cudss_solve")
    logdet = _register_pair(registrations, "cudss_logdet")
    solve_logdet = _register_pair(registrations, "cudss_solve_logdet")
    error = None if solve else "cudss_solve handler is missing or failed to register"
    return _RegistrationState(solve, logdet, solve_logdet, error)


def _require_handler(operation: str) -> _RegistrationState:
    state = _registration_state()
    if not getattr(state, operation):
        detail = f": {state.error}" if state.error else ""
        raise BackendUnavailableError(
            f"cudss_ffi {operation} handler is unavailable{detail}"
        )
    return state


@lru_cache(maxsize=1)
def is_available() -> bool:
    if not _registration_state().solve:
        return False
    try:
        if not any(device.platform == "gpu" for device in jax.devices()):
            return False
        data = jnp.asarray([1.0], dtype=jnp.float32)
        indices = np.asarray([[0], [0]], dtype=np.int32)
        rhs = jnp.asarray([1.0], dtype=jnp.float32)
        _call_solve(data, indices, (1, 1), rhs, MatrixType.SPD).block_until_ready()
    except Exception:
        _LOGGER.debug("cudss_ffi handler verification failed", exc_info=True)
        return False
    return True


def _environment_int(name: str, default: int = -1) -> np.int64:
    value = os.environ.get(name)
    if value is None or value == "":
        return np.int64(default)
    try:
        return np.int64(value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got {value!r}") from error


def _result_dtype(*dtypes) -> np.dtype:
    dtype = np.dtype(jnp.result_type(*dtypes))
    if dtype in (np.dtype(np.float32), np.dtype(np.float64)):
        return dtype
    return np.dtype(np.float64)


def _target(base: str, dtype: np.dtype) -> str:
    return f"{base}_f32" if dtype == np.dtype(np.float32) else base


def _dense_layout(ndim: int) -> tuple[int, int] | None:
    return _COL_MAJOR_2D if ndim == 2 else None


def _prepare_matrix(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
    matrix_type: MatrixType,
    dtype: np.dtype,
) -> _PreparedMatrix:
    require_square(shape, "cudss_ffi")
    upper = matrix_type in (MatrixType.SPD, MatrixType.SYMMETRIC)
    csr = coo_to_csr(indices, shape, index_dtype=np.int32, upper=upper)
    values = data if csr.order_is_identity else data[csr.order]
    return _PreparedMatrix(
        row_ptr=jnp.asarray(csr.indptr),
        col_idx=jnp.asarray(csr.col_idx),
        data=values.astype(dtype),
        factor_token=np.int64(csr.factor_token),
        dtype=dtype,
    )


def _attributes(
    prepared: _PreparedMatrix, matrix_type: MatrixType
) -> dict[str, np.int64]:
    return {
        "matrix_type": _MATRIX_TYPE_CODES[matrix_type],
        "factor_token": prepared.factor_token,
        **_CudssConfig.from_environment().attributes(),
    }


def _call_solve(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
    b: jax.Array,
    matrix_type: MatrixType,
) -> jax.Array:
    _require_handler("solve")
    dtype = _result_dtype(data.dtype, b.dtype)
    prepared = _prepare_matrix(data, indices, shape, matrix_type, dtype)
    layout = _dense_layout(b.ndim)
    call = jax.ffi.ffi_call(
        _target("cudss_solve", dtype),
        jax.ShapeDtypeStruct(b.shape, dtype),
        input_layouts=(None, None, None, layout),
        output_layouts=layout,
        vmap_method="sequential",
    )
    result = call(
        prepared.row_ptr,
        prepared.col_idx,
        prepared.data,
        b.astype(dtype),
        **_attributes(prepared, matrix_type),
    )
    return result.astype(jnp.result_type(data.dtype, b.dtype))


def solve(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
    b: jax.Array,
    *,
    method: str = "lu",
) -> jax.Array:
    require_method(method, ("lu",), "cudss_ffi")
    return _call_solve(data, indices, shape, b, MatrixType.GENERAL)


def cholesky_solve(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
    b: jax.Array,
) -> jax.Array:
    return _call_solve(data, indices, shape, b, MatrixType.SPD)


def cholesky_solve_and_logdet(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
    b: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    state = _registration_state()
    if not state.solve_logdet:
        return cholesky_solve(data, indices, shape, b), logdet(data, indices, shape)

    dtype = _result_dtype(data.dtype, b.dtype)
    prepared = _prepare_matrix(data, indices, shape, MatrixType.SPD, dtype)
    layout = _dense_layout(b.ndim)
    call = jax.ffi.ffi_call(
        _target("cudss_solve_logdet", dtype),
        (
            jax.ShapeDtypeStruct(b.shape, dtype),
            jax.ShapeDtypeStruct((), dtype),
        ),
        input_layouts=(None, None, None, layout),
        output_layouts=(layout, None),
        vmap_method="sequential",
    )
    solution, determinant = call(
        prepared.row_ptr,
        prepared.col_idx,
        prepared.data,
        b.astype(dtype),
        **_attributes(prepared, MatrixType.SPD),
    )
    return (
        solution.astype(jnp.result_type(data.dtype, b.dtype)),
        determinant.astype(data.dtype),
    )


def logdet(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
    *,
    matrix_type: str = "spd",
) -> jax.Array:
    try:
        selected_type = MatrixType(matrix_type)
    except ValueError as error:
        choices = ", ".join(value.value for value in MatrixType)
        raise ValueError(
            f"unknown cudss_ffi matrix type {matrix_type!r}; expected one of: {choices}"
        ) from error
    if not _registration_state().logdet:
        _LOGGER.info("cudss_ffi logdet handler unavailable; using CHOLMOD")
        from .cholmod_backend import logdet as cpu_logdet

        return cpu_logdet(data, indices, shape)

    dtype = _result_dtype(data.dtype)
    prepared = _prepare_matrix(data, indices, shape, selected_type, dtype)
    call = jax.ffi.ffi_call(
        _target("cudss_logdet", dtype),
        jax.ShapeDtypeStruct((), dtype),
        vmap_method="sequential",
    )
    result = call(
        prepared.row_ptr,
        prepared.col_idx,
        prepared.data,
        **_attributes(prepared, selected_type),
    )
    return result.astype(data.dtype)


def build_factor(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
):
    from sparsejax.ops.cholesky import CholeskyFactor

    def solve_rhs(b: jax.Array) -> jax.Array:
        return cholesky_solve(data, indices, shape, b)

    determinant = float(jnp.asarray(logdet(data, indices, shape)))
    return CholeskyFactor(solve_fn=solve_rhs, logdet_val=determinant)
