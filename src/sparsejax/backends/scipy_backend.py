from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ._common import BackendExecutionError, CallbackResult, require_method


_METHODS = ("lu", "cg")


def _to_csr(data, indices: np.ndarray, shape: tuple[int, int]):
    import scipy.sparse as sp

    return sp.coo_matrix(
        (np.asarray(data), (indices[0], indices[1])), shape=shape
    ).tocsr()


def _solve_cg(matrix, rhs: np.ndarray) -> np.ndarray:
    import scipy.sparse.linalg as spla

    columns = rhs.T if rhs.ndim == 2 else rhs[None, :]
    solutions = []
    for column in columns:
        solution, info = spla.cg(matrix, column)
        if info != 0:
            reason = "did not converge" if info > 0 else "received invalid input"
            raise BackendExecutionError(f"scipy cg {reason} (solver status {info})")
        solutions.append(solution)
    result = np.stack(solutions, axis=1)
    return result[:, 0] if rhs.ndim == 1 else result


def _solve_host(
    data,
    rhs,
    indices: np.ndarray,
    shape: tuple[int, int],
    method: str,
) -> np.ndarray:
    import scipy.sparse.linalg as spla

    matrix = _to_csr(data, indices, shape)
    rhs_array = np.asarray(rhs)
    try:
        if method == "lu":
            return np.asarray(spla.spsolve(matrix, rhs_array))
        return _solve_cg(matrix, rhs_array)
    except BackendExecutionError:
        raise
    except Exception as error:
        raise BackendExecutionError(f"scipy {method} solve failed: {error}") from error


def solve(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
    b: jax.Array,
    *,
    method: str = "lu",
) -> jax.Array:
    method = require_method(method, _METHODS, "scipy")
    result = CallbackResult(b.shape, np.dtype(jnp.result_type(data.dtype, b.dtype)))

    def host(data_host, rhs_host):
        return result.normalize(
            _solve_host(data_host, rhs_host, indices, shape, method)
        )

    return jax.pure_callback(host, result.descriptor, data, b)


def cholesky_solve(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
    b: jax.Array,
) -> jax.Array:
    return solve(data, indices, shape, b, method="lu")


def _permutation_sign(permutation: np.ndarray) -> int:
    visited = np.zeros(permutation.size, dtype=bool)
    cycles = 0
    for start in range(permutation.size):
        if visited[start]:
            continue
        cycles += 1
        current = start
        while not visited[current]:
            visited[current] = True
            current = int(permutation[current])
    return -1 if (permutation.size - cycles) % 2 else 1


def _factor_logdet(factor) -> float:
    diagonal = np.asarray(factor.U.diagonal())
    if np.any(diagonal == 0):
        raise BackendExecutionError("scipy factorization produced a singular matrix")
    sign = (
        _permutation_sign(np.asarray(factor.perm_r))
        * _permutation_sign(np.asarray(factor.perm_c))
        * int(np.prod(np.sign(diagonal)))
    )
    if sign <= 0:
        raise BackendExecutionError("logdet requires a positive determinant")
    return float(np.sum(np.log(np.abs(diagonal))))


def _factorize(data, indices: np.ndarray, shape: tuple[int, int]):
    import scipy.sparse.linalg as spla

    try:
        return spla.splu(_to_csr(data, indices, shape).tocsc())
    except Exception as error:
        raise BackendExecutionError(f"scipy factorization failed: {error}") from error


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

    def host(data_host, rhs_host):
        factor = _factorize(data_host, indices, shape)
        solved = solve_result.normalize(factor.solve(np.asarray(rhs_host)))
        determinant = logdet_result.normalize(_factor_logdet(factor))
        return solved, determinant

    return jax.pure_callback(
        host,
        (solve_result.descriptor, logdet_result.descriptor),
        data,
        b,
    )


solve_and_logdet = cholesky_solve_and_logdet


def logdet(
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple[int, int],
) -> jax.Array:
    result = CallbackResult((), np.dtype(data.dtype))

    def host(data_host):
        return result.normalize(_factor_logdet(_factorize(data_host, indices, shape)))

    return jax.pure_callback(host, result.descriptor, data)


def build_factor(data: np.ndarray, indices: np.ndarray, shape: tuple[int, int]):
    from sparsejax.ops.cholesky import CholeskyFactor

    factor = _factorize(data, indices, shape)
    determinant = _factor_logdet(factor)

    def solve_rhs(b):
        try:
            return jnp.asarray(factor.solve(np.asarray(b)))
        except Exception as error:
            raise BackendExecutionError(
                f"scipy factor solve failed: {error}"
            ) from error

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
    import scipy.sparse as sp

    left = sp.coo_matrix((np.asarray(a_data), (a_row, a_col)), shape=a_shape).tocsr()
    right = sp.coo_matrix((np.asarray(b_data), (b_row, b_col)), shape=b_shape).tocsr()
    result = (left @ right).tocoo()
    return (
        np.asarray(result.data),
        np.asarray(result.row, dtype=np.int32),
        np.asarray(result.col, dtype=np.int32),
        (a_shape[0], b_shape[1]),
    )
