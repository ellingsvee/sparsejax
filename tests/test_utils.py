from __future__ import annotations

import jax
import pytest

from sparsejax import backends
from sparsejax.utils import _device_kind_for_data, _resolve_backend


class _TracerLikeData:
    pass


class _FakeMatrix:
    data = _TracerLikeData()


def test_device_kind_for_tracer_like_data_uses_default_backend(monkeypatch):
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")

    assert _device_kind_for_data(_TracerLikeData()) == "gpu"


def test_resolve_backend_uses_default_backend_for_tracer_like_data(monkeypatch):
    calls = []

    def fake_select_backend(device_kind: str, *, spd: bool = False) -> str:
        calls.append((device_kind, spd))
        return "cudss_ffi"

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(backends, "select_backend", fake_select_backend)

    assert _resolve_backend(_FakeMatrix(), "auto", spd=True) == "cudss_ffi"
    assert calls == [("gpu", True)]


def test_unknown_backend_lists_valid_choices():
    with pytest.raises(ValueError, match="unknown backend.*scipy.*cudss_ffi"):
        backends.backend_info("missing")


def test_unavailable_backend_reports_reason_and_install_hint(monkeypatch):
    status = backends.BackendStatus(False, "ImportError: dependency missing")
    monkeypatch.setattr(backends, "backend_status", lambda name: status)

    with pytest.raises(
        RuntimeError,
        match="dependency missing.*Install sparsejax with the cholmod extra",
    ):
        backends.require_backend("cholmod")
