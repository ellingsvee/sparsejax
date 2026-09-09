from __future__ import annotations

import atexit
import hashlib
import threading
from dataclasses import dataclass, replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ._common import CallbackResult, require_method


@dataclass(frozen=True, slots=True)
class _CacheEntry:
    solver: Any
    pattern_digest: bytes
    data_digest: bytes


_CACHE: _CacheEntry | None = None
_LOCK = threading.RLock()


def _clear_cache() -> None:
    global _CACHE
    with _LOCK:
        if _CACHE is not None:
            _CACHE.solver.close()
            _CACHE = None


atexit.register(_clear_cache)


def _digest(*arrays: np.ndarray) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    for array in arrays:
        value = np.ascontiguousarray(array)
        h.update(value.dtype.str.encode())
        h.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        h.update(value.tobytes())
    return h.digest()


def _lower_matrix(data: np.ndarray, indices: np.ndarray, shape):
    import scipy.sparse as sp

    row = np.asarray(indices[0])
    col = np.asarray(indices[1])
    upper = row <= col
    values = np.asarray(data)[upper]
    return sp.coo_matrix(
        (values, (col[upper], row[upper])),
        shape=shape,
    )


def _pattern_digest(indices: np.ndarray, shape) -> bytes:
    shape_array = np.asarray(shape, dtype=np.int64)
    row = np.asarray(indices[0])
    col = np.asarray(indices[1])
    upper = row <= col
    return _digest(shape_array, col[upper], row[upper])


def _numeric_digest(data: np.ndarray, indices: np.ndarray) -> bytes:
    row = np.asarray(indices[0])
    col = np.asarray(indices[1])
    return _digest(np.asarray(data)[row <= col])


def _get_or_build_entry(data: np.ndarray, indices: np.ndarray, shape) -> _CacheEntry:
    global _CACHE

    from sTiles import sTiles

    pattern_digest = _pattern_digest(indices, shape)
    data_digest = _numeric_digest(data, indices)
    if _CACHE is None or _CACHE.pattern_digest != pattern_digest:
        if _CACHE is not None:
            _CACHE.solver.close()
            _CACHE = None
        _CACHE = _CacheEntry(
            solver=sTiles(_lower_matrix(data, indices, shape), inverse=True),
            pattern_digest=pattern_digest,
            data_digest=data_digest,
        )
    elif _CACHE.data_digest != data_digest:
        _CACHE.solver.update(_lower_matrix(data, indices, shape))
        _CACHE = replace(_CACHE, data_digest=data_digest)
    return _CACHE


def solve(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
    b: jax.Array,
    *,
    method: str = "lu",
) -> jax.Array:
    require_method(method, ("lu",), "stiles")
    return cholesky_solve(data, indices, shape, b)


def cholesky_solve(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
    b: jax.Array,
) -> jax.Array:
    result = CallbackResult(b.shape, np.dtype(jnp.result_type(data.dtype, b.dtype)))

    def _host(data_h, b_h):
        with _LOCK:
            entry = _get_or_build_entry(np.asarray(data_h), indices, shape)
            solved = entry.solver.solve(np.asarray(b_h))
        return result.normalize(solved)

    return jax.pure_callback(_host, result.descriptor, data, b)


def cholesky_solve_and_logdet(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
    b: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    solve_result = CallbackResult(
        b.shape, np.dtype(jnp.result_type(data.dtype, b.dtype))
    )
    logdet_result = CallbackResult((), np.dtype(data.dtype))

    def _host(data_h, b_h):
        with _LOCK:
            entry = _get_or_build_entry(np.asarray(data_h), indices, shape)
            solved = entry.solver.solve(np.asarray(b_h))
            ld = entry.solver.logdet
        return solve_result.normalize(solved), logdet_result.normalize(ld)

    return jax.pure_callback(
        _host,
        (solve_result.descriptor, logdet_result.descriptor),
        data,
        b,
    )


def logdet(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
) -> jax.Array:
    result = CallbackResult((), np.dtype(data.dtype))

    def _host(data_h):
        with _LOCK:
            entry = _get_or_build_entry(np.asarray(data_h), indices, shape)
            value = entry.solver.logdet
        return result.normalize(value)

    return jax.pure_callback(_host, result.descriptor, data)


def selected_inverse_entries(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
) -> jax.Array:
    callback_result = CallbackResult((indices.shape[1],), np.dtype(data.dtype))
    row = np.asarray(indices[0])
    col = np.asarray(indices[1])

    def _host(data_h):
        with _LOCK:
            entry = _get_or_build_entry(np.asarray(data_h), indices, shape)
            entry.solver.selinv()
            result = np.empty(callback_result.shape, dtype=np.float64)
            for current_row in np.unique(row):
                mask = row == current_row
                result[mask] = entry.solver.selinv_row(current_row, col[mask])
        return callback_result.normalize(result)

    return jax.pure_callback(_host, callback_result.descriptor, data)


def build_factor(data: np.ndarray, indices: np.ndarray, shape):
    from sparsejax.ops.cholesky import CholeskyFactor

    data_copy = np.array(data, copy=True)
    with _LOCK:
        entry = _get_or_build_entry(data_copy, indices, shape)
        ld = float(entry.solver.logdet)

    def solve(b):
        with _LOCK:
            current = _get_or_build_entry(data_copy, indices, shape)
            result = current.solver.solve(np.asarray(b))
        return jnp.asarray(result, dtype=jnp.result_type(data_copy.dtype, b.dtype))

    return CholeskyFactor(solve_fn=solve, logdet_val=ld)
