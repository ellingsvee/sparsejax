from __future__ import annotations

from functools import partial

import jax
import numpy as np

from sparsejax import backends
from sparsejax.backends._common import require_method
from sparsejax.sparse import SparseMatrix
from sparsejax.utils import _resolve_backend, _validate_rhs, _validate_square


def _dispatch_solve(
    backend_name: str,
    data: jax.Array,
    indices: np.ndarray,
    shape: tuple,
    b: jax.Array,
    method: str,
) -> jax.Array:
    module = backends.load_backend(backend_name)
    return module.solve(data, indices, shape, b, method=method)


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4, 5, 6))
def _spsolve_impl(
    data: jax.Array,
    b: jax.Array,
    indices: np.ndarray,
    shape: tuple,
    backend_name: str,
    method: str,
    transpose: bool,
):
    if transpose:
        solve_indices = indices[::-1]
        shp = (shape[1], shape[0])
    else:
        solve_indices = indices
        shp = shape
    return _dispatch_solve(backend_name, data, solve_indices, shp, b, method)


def _spsolve_fwd(data, b, indices, shape, backend_name, method, transpose):
    x = _spsolve_impl(data, b, indices, shape, backend_name, method, transpose)
    return x, (data, x)


def _spsolve_bwd(indices, shape, backend_name, method, transpose, residuals, g):
    data, x = residuals
    lam = _spsolve_impl(data, g, indices, shape, backend_name, method, not transpose)
    if transpose:
        row_idx, col_idx = indices[1], indices[0]
    else:
        row_idx, col_idx = indices[0], indices[1]
    g_data = -lam[row_idx] * x[col_idx]
    if g_data.ndim == 2:
        g_data = g_data.sum(axis=-1)
    return (g_data, lam)


_spsolve_impl.defvjp(_spsolve_fwd, _spsolve_bwd)


def spsolve(
    A: SparseMatrix,
    b: jax.Array,
    *,
    backend: str | None = "auto",
    method: str = "lu",
    spd: bool = False,
    transpose: bool = False,
) -> jax.Array:
    _validate_square(A, "spsolve")
    _validate_rhs(A, b, "spsolve", transpose=transpose)
    backend_name = _resolve_backend(A, backend, spd=spd)
    if backend_name == "stiles":
        if not spd:
            raise ValueError("stiles backend requires spsolve(..., spd=True)")
        require_method(method, ("lu",), "stiles")
        from .cholesky import cholesky_solve

        return cholesky_solve(A, b, backend=backend_name)
    return _spsolve_impl(A.data, b, A.indices, A.shape, backend_name, method, transpose)
