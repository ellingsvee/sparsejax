from __future__ import annotations


import jax

from sparsejax.sparse import SparseMatrix
from sparsejax import backends


def _normalize_device_kind(device_kind: str) -> str:
    if device_kind in ("cuda", "rocm"):
        return "gpu"
    return device_kind


def _device_kind_for_data(data) -> str:
    try:
        device = data.device
        if callable(device):
            device = device()
        platform = getattr(device, "platform", None)
        if platform is not None:
            return _normalize_device_kind(platform)
    except Exception:
        pass

    # Inside jit/grad, ``data`` may be a tracer without a concrete device.
    try:
        default_dev = jax.config.values.get("jax_default_device")
        platform = getattr(default_dev, "platform", None)
        if platform is not None:
            return _normalize_device_kind(platform)
    except Exception:
        pass
    try:
        return _normalize_device_kind(jax.default_backend())
    except Exception:
        return "cpu"


def _resolve_backend(
    A: SparseMatrix, backend: str | None, spd: bool = True
) -> backends.BackendName:
    if backend is not None and backend != "auto":
        return backends.require_backend(backend)
    device_kind = _device_kind_for_data(A.data)
    return backends.select_backend(device_kind, spd=spd)


def _validate_square(A: SparseMatrix, operation: str) -> None:
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"{operation} requires a square matrix, got shape {A.shape}")


def _validate_rhs(
    A: SparseMatrix,
    rhs,
    operation: str,
    *,
    transpose: bool = False,
) -> None:
    if rhs.ndim not in (1, 2):
        raise ValueError(
            f"{operation} requires a 1D or 2D right-hand side, got shape {rhs.shape}"
        )
    expected = A.shape[1] if transpose else A.shape[0]
    if rhs.shape[0] != expected:
        op_shape = (A.shape[1], A.shape[0]) if transpose else A.shape
        raise ValueError(
            f"{operation} shape mismatch: matrix {op_shape}, right-hand side {rhs.shape}"
        )
