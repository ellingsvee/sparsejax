from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from typing import Literal, cast

from ._common import BackendModule, BackendUnavailableError

BackendName = Literal[
    "scipy", "cholmod", "cholmod_takahashi", "stiles", "cudss", "cudss_ffi"
]


@dataclass(frozen=True, slots=True)
class BackendInfo:
    name: BackendName
    module: str
    dependencies: tuple[str, ...]
    install_hint: str


@dataclass(frozen=True, slots=True)
class BackendStatus:
    available: bool
    reason: str | None = None


_BACKENDS = (
    BackendInfo("scipy", "scipy_backend", ("scipy.sparse",), "Install scipy."),
    BackendInfo(
        "cholmod",
        "cholmod_backend",
        ("sksparse.cholmod",),
        "Install sparsejax with the cholmod extra.",
    ),
    BackendInfo(
        "cholmod_takahashi",
        "cholmod_backend",
        ("sksparse.cholmod", "sparsejax.rust_backend"),
        "Install sparsejax with the cholmod and rust extras.",
    ),
    BackendInfo(
        "stiles",
        "stiles_backend",
        ("sTiles",),
        "Install sparsejax with the stiles extra.",
    ),
    BackendInfo(
        "cudss",
        "cudss_backend",
        ("cupy", "nvmath.sparse.advanced"),
        "Install sparsejax with the cuda extra.",
    ),
    BackendInfo(
        "cudss_ffi",
        "cudss_ffi_backend",
        (),
        "Build sparsejax from source with the cuda extra.",
    ),
)
_BY_NAME = {backend.name: backend for backend in _BACKENDS}
_LOGGER = logging.getLogger(__name__)


def backend_info(name: str) -> BackendInfo:
    try:
        return _BY_NAME[cast(BackendName, name)]
    except KeyError:
        choices = ", ".join(_BY_NAME)
        raise ValueError(
            f"unknown backend {name!r}; expected one of: {choices}"
        ) from None


def load_backend(name: str) -> BackendModule:
    info = backend_info(name)
    module = import_module(f"{__name__}.{info.module}")
    return cast(BackendModule, module)


@lru_cache(maxsize=None)
def backend_status(name: str) -> BackendStatus:
    info = backend_info(name)
    try:
        for dependency in info.dependencies:
            import_module(dependency)
        if info.name == "cudss_ffi":
            module = import_module(f"{__name__}.{info.module}")
            if not module.is_available():
                raise RuntimeError("native CUDA FFI handlers are not usable")
    except Exception as error:
        status = BackendStatus(False, f"{type(error).__name__}: {error}")
        _LOGGER.debug("backend %s is unavailable: %s", info.name, status.reason)
    else:
        status = BackendStatus(True)
        _LOGGER.debug("backend %s is available", info.name)

    return status


def is_available(name: BackendName) -> bool:
    return backend_status(name).available


def available_backends() -> list[str]:
    return [backend.name for backend in _BACKENDS if is_available(backend.name)]


def require_backend(name: str) -> BackendName:
    info = backend_info(name)
    status = backend_status(info.name)
    if not status.available:
        detail = f" ({status.reason})" if status.reason else ""
        raise BackendUnavailableError(
            f"backend {name!r} is unavailable{detail}. {info.install_hint}"
        )
    return info.name


def select_backend(device_kind: str, *, spd: bool = False) -> BackendName:
    candidates: tuple[BackendName, ...]
    if device_kind == "gpu":
        if is_available("cudss_ffi"):
            return "cudss_ffi"
        status = backend_status("cudss_ffi")
        detail = f" ({status.reason})" if status.reason else ""
        raise BackendUnavailableError(
            "automatic GPU backend selection requires 'cudss_ffi'"
            f"{detail}. Build sparsejax from source with the cuda extra. "
            "To explicitly use the slower callback backend, pass backend='cudss'."
        )
    elif spd:
        candidates = ("stiles", "cholmod_takahashi", "cholmod", "scipy")
    else:
        candidates = ("scipy",)

    for name in candidates:
        if is_available(name):
            _LOGGER.debug(
                "selected backend %s for device=%s, spd=%s",
                name,
                device_kind,
                spd,
            )
            return name
    raise RuntimeError(
        f"no sparse backend is available for device={device_kind!r}, spd={spd}; "
        "install scipy for the baseline CPU backend"
    )
