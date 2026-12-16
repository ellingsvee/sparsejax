from __future__ import annotations

import itertools
import threading
import weakref
from dataclasses import dataclass
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np

from sparsejax.pattern import Pattern

try:
    from sparsejax import _native
except ImportError:
    _native = None

_LOCK = threading.Lock()
_SYMBOLICS: weakref.WeakKeyDictionary[Pattern, dict[int, Symbolic]] = (
    weakref.WeakKeyDictionary()
)
_SLOTS = itertools.count(1)

SPD = 1
GENERAL = 0


@dataclass(frozen=True, eq=False)
class Symbolic:
    id: int
    n: int
    nnz: int
    xsize: int
    nsuper: int
    nnz_l: int
    ordering: int

    def __hash__(self) -> int:
        return hash(self.id)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Symbolic) and other.id == self.id


def available() -> bool:
    return _native is not None


def has_cuda() -> bool:
    return _native is not None and bool(_native.has_cuda)


def _require() -> None:
    if _native is None:
        raise ImportError(
            "sparsejax._native is not built. Install SuiteSparse (apt install "
            "libsuitesparse-dev, or conda-forge suitesparse) and reinstall sparsejax."
        )


@cache
def register() -> None:
    _require()
    for name, target in _native.cpu_targets().items():
        jax.ffi.register_ffi_target(name, target, platform="cpu")
    if has_cuda():
        for name, registration in _native.gpu_types().items():
            jax.ffi.register_ffi_type(name, registration, platform="CUDA")
        for name, target in _native.gpu_targets().items():
            jax.ffi.register_ffi_target(name, target, platform="CUDA")


def symbolic(pattern: Pattern, ordering: int = -1) -> Symbolic:
    """CHOLMOD supernodal analysis of a structurally symmetric pattern (cached per pattern)."""
    _require()
    with _LOCK:
        cached = _SYMBOLICS.setdefault(pattern, {}).get(ordering)
    if cached is not None:
        return cached
    if not pattern.is_symmetric:
        raise ValueError("the sparsity pattern must be structurally symmetric")
    info = _native.analyze(
        pattern.indptr.astype(np.int64),
        pattern.indices.astype(np.int64),
        pattern.shape[0],
        ordering,
    )
    result = Symbolic(
        id=int(info["id"]),
        n=pattern.shape[0],
        nnz=pattern.nnz,
        xsize=int(info["xsize"]),
        nsuper=int(info["nsuper"]),
        nnz_l=int(info["nnz_l"]),
        ordering=int(info["ordering"]),
    )
    weakref.finalize(result, _native.release, result.id)
    with _LOCK:
        return _SYMBOLICS[pattern].setdefault(ordering, result)


def next_slot() -> int:
    return next(_SLOTS)


def _struct(shape: tuple[int, ...], dtype) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(shape, dtype)


def _col_major(ndim: int) -> tuple[int, ...]:
    return tuple(range(ndim - 2)) + (ndim - 1, ndim - 2)


def chol_factor(values: jax.Array, sym: Symbolic) -> jax.Array:
    register()
    out = _struct(values.shape[:-1] + (sym.xsize,), values.dtype)
    call = jax.ffi.ffi_call("sj_chol_factor", out, vmap_method="broadcast_all")
    return call(values, symbolic=np.int64(sym.id))


def chol_solve(lx: jax.Array, b: jax.Array, sym: Symbolic) -> jax.Array:
    register()
    call = jax.ffi.ffi_call(
        "sj_chol_solve", _struct(b.shape, b.dtype), vmap_method="broadcast_all"
    )
    return call(lx, b, symbolic=np.int64(sym.id))


def chol_logdet(lx: jax.Array, sym: Symbolic) -> jax.Array:
    register()
    call = jax.ffi.ffi_call(
        "sj_chol_logdet", _struct(lx.shape[:-1], lx.dtype), vmap_method="broadcast_all"
    )
    return call(lx, symbolic=np.int64(sym.id))


def chol_selinv(lx: jax.Array, sym: Symbolic) -> jax.Array:
    register()
    out = _struct(lx.shape[:-1] + (sym.nnz,), lx.dtype)
    call = jax.ffi.ffi_call("sj_chol_selinv", out, vmap_method="broadcast_all")
    return call(lx, symbolic=np.int64(sym.id))


@dataclass(frozen=True)
class CudssConfig:
    matrix_type: int = SPD
    reordering_alg: int = -1
    factorization_alg: int = -1
    solve_alg: int = -1
    ir_steps: int = -1

    def attrs(self) -> dict[str, np.int64]:
        return {
            "matrix_type": np.int64(self.matrix_type),
            "reordering_alg": np.int64(self.reordering_alg),
            "factorization_alg": np.int64(self.factorization_alg),
            "solve_alg": np.int64(self.solve_alg),
            "ir_steps": np.int64(self.ir_steps),
        }


def cudss_factor(
    indptr: jax.Array,
    indices: jax.Array,
    values: jax.Array,
    slot: int,
    config: CudssConfig,
) -> jax.Array:
    register()
    out = _struct(values.shape[:-1] + (1,), jnp.int32)
    call = jax.ffi.ffi_call(
        "sj_cudss_factor", out, vmap_method="broadcast_all", has_side_effect=True
    )
    return call(indptr, indices, values, slot=np.int64(slot), **config.attrs())


def cudss_solve(
    indptr: jax.Array,
    indices: jax.Array,
    values: jax.Array,
    token: jax.Array,
    b: jax.Array,
    slot: int,
    config: CudssConfig,
) -> jax.Array:
    register()
    layout = _col_major(b.ndim)
    call = jax.ffi.ffi_call(
        "sj_cudss_solve",
        _struct(b.shape, b.dtype),
        vmap_method="broadcast_all",
        input_layouts=[None, None, None, None, layout],
        output_layouts=layout,
    )
    return call(
        indptr,
        indices,
        values,
        token,
        b,
        slot=np.int64(slot),
        matrix_type=np.int64(config.matrix_type),
    )


def cudss_logdet(token: jax.Array, dtype, slot: int, config: CudssConfig) -> jax.Array:
    register()
    call = jax.ffi.ffi_call(
        "sj_cudss_logdet", _struct(token.shape[:-1], dtype), vmap_method="broadcast_all"
    )
    return call(token, slot=np.int64(slot), matrix_type=np.int64(config.matrix_type))


def cudss_selinv(values: jax.Array, sym: Symbolic) -> jax.Array:
    register()
    out = _struct(values.shape[:-1] + (sym.nnz,), values.dtype)
    call = jax.ffi.ffi_call("sj_cudss_selinv", out, vmap_method="broadcast_all")
    return call(values, symbolic=np.int64(sym.id))
