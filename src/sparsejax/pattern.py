from __future__ import annotations

import hashlib
import threading
import weakref
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

_INT32_MAX = np.iinfo(np.int32).max
_INTERNED: weakref.WeakValueDictionary[bytes, Pattern] = weakref.WeakValueDictionary()
_LOCK = threading.Lock()


def _index_dtype(shape: tuple[int, int], nnz: int) -> np.dtype:
    if max(shape[0], shape[1], nnz) > _INT32_MAX:
        return np.dtype(np.int64)
    return np.dtype(np.int32)


def _frozen(array: np.ndarray) -> np.ndarray:
    array = np.ascontiguousarray(array)
    array.flags.writeable = False
    return array


def _digest(shape: tuple[int, int], indptr: np.ndarray, indices: np.ndarray) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(np.asarray(shape, dtype=np.int64).tobytes())
    h.update(indptr.astype(np.int64, copy=False).tobytes())
    h.update(indices.astype(np.int64, copy=False).tobytes())
    return h.digest()


def _normalize_shape(shape: tuple[int, int]) -> tuple[int, int]:
    dims = tuple(int(d) for d in shape)
    if len(dims) != 2 or dims[0] < 0 or dims[1] < 0:
        raise ValueError(f"shape must be two non-negative integers, got {shape!r}")
    return dims[0], dims[1]


def _validate_csr(
    indptr: np.ndarray, indices: np.ndarray, shape: tuple[int, int]
) -> None:
    m, n = shape
    if indptr.ndim != 1 or indptr.shape[0] != m + 1:
        raise ValueError(f"indptr must have length {m + 1}, got {indptr.shape}")
    if indices.ndim != 1 or indices.shape[0] != indptr[-1] or indptr[0] != 0:
        raise ValueError("indptr and indices are inconsistent")
    if np.any(np.diff(indptr) < 0):
        raise ValueError("indptr must be non-decreasing")
    if indices.size == 0:
        return
    if indices.min() < 0 or indices.max() >= n:
        raise ValueError(f"column indices out of bounds for shape {shape}")
    row_start = np.zeros(indices.shape[0], dtype=bool)
    row_start[indptr[:-1][np.diff(indptr) > 0]] = True
    if np.any((np.diff(indices) <= 0) & ~row_start[1:]):
        raise ValueError("column indices must be strictly increasing within each row")


@dataclass(frozen=True, eq=False)
class Pattern:
    """Static sparsity pattern in canonical CSR form (sorted, no duplicates)."""

    indptr: np.ndarray
    indices: np.ndarray
    shape: tuple[int, int]
    key: bytes = field(default=b"", repr=False)

    def __post_init__(self) -> None:
        shape = _normalize_shape(self.shape)
        indptr = np.asarray(self.indptr)
        indices = np.asarray(self.indices)
        _validate_csr(indptr, indices, shape)
        dtype = _index_dtype(shape, indices.shape[0])
        indptr = _frozen(indptr.astype(dtype, copy=False))
        indices = _frozen(indices.astype(dtype, copy=False))
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "indptr", indptr)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "key", _digest(shape, indptr, indices))

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Pattern):
            return NotImplemented
        return (
            self.key == other.key
            and self.shape == other.shape
            and np.array_equal(self.indptr, other.indptr)
            and np.array_equal(self.indices, other.indices)
        )

    def __repr__(self) -> str:
        return f"Pattern(shape={self.shape}, nnz={self.nnz})"

    @classmethod
    def from_csr(
        cls, indptr: np.ndarray, indices: np.ndarray, shape: tuple[int, int]
    ) -> Pattern:
        """Pattern from canonical CSR arrays (sorted column indices, no duplicates)."""
        return intern(cls(np.asarray(indptr), np.asarray(indices), shape))

    @classmethod
    def from_coo(
        cls, row: np.ndarray, col: np.ndarray, shape: tuple[int, int]
    ) -> tuple[Pattern, np.ndarray]:
        """Pattern from COO indices; also returns the canonical position of every input entry."""
        shape = _normalize_shape(shape)
        row = np.asarray(row, dtype=np.int64).reshape(-1)
        col = np.asarray(col, dtype=np.int64).reshape(-1)
        if row.shape != col.shape:
            raise ValueError(
                f"row and col must have the same length, got {row.shape} and {col.shape}"
            )
        if row.size and (
            row.min() < 0
            or col.min() < 0
            or row.max() >= shape[0]
            or col.max() >= shape[1]
        ):
            raise ValueError(f"indices out of bounds for shape {shape}")
        linear = row * shape[1] + col
        unique, positions = np.unique(linear, return_inverse=True)
        unique_rows = unique // max(shape[1], 1)
        indptr = np.zeros(shape[0] + 1, dtype=np.int64)
        np.cumsum(np.bincount(unique_rows, minlength=shape[0]), out=indptr[1:])
        pattern = cls.from_csr(indptr, unique % max(shape[1], 1), shape)
        return pattern, _frozen(positions.reshape(-1).astype(pattern.indices.dtype))

    @property
    def nnz(self) -> int:
        return int(self.indices.shape[0])

    @property
    def cols(self) -> np.ndarray:
        return self.indices

    @cached_property
    def rows(self) -> np.ndarray:
        counts = np.diff(self.indptr)
        return _frozen(
            np.repeat(np.arange(self.shape[0], dtype=self.indices.dtype), counts)
        )

    @cached_property
    def _transpose_plan(self) -> tuple[Pattern, np.ndarray]:
        order = np.lexsort((self.rows, self.cols))
        indptr = np.zeros(self.shape[1] + 1, dtype=np.int64)
        np.cumsum(np.bincount(self.cols, minlength=self.shape[1]), out=indptr[1:])
        pattern = Pattern.from_csr(
            indptr, self.rows[order], (self.shape[1], self.shape[0])
        )
        return pattern, _frozen(order.astype(self.indices.dtype))

    @property
    def transpose(self) -> Pattern:
        return self._transpose_plan[0]

    @property
    def transpose_perm(self) -> np.ndarray:
        return self._transpose_plan[1]

    @cached_property
    def is_symmetric(self) -> bool:
        return self.shape[0] == self.shape[1] and self.transpose == self

    @cached_property
    def diag_positions(self) -> np.ndarray:
        return _frozen(
            np.flatnonzero(self.rows == self.cols).astype(self.indices.dtype)
        )

    @cached_property
    def upper_positions(self) -> np.ndarray:
        return _frozen(
            np.flatnonzero(self.rows <= self.cols).astype(self.indices.dtype)
        )

    def select(self, positions: np.ndarray) -> Pattern:
        """Pattern made of the entries at the given canonical positions (sorted)."""
        positions = np.asarray(positions)
        rows = self.rows[positions]
        indptr = np.zeros(self.shape[0] + 1, dtype=np.int64)
        np.cumsum(np.bincount(rows, minlength=self.shape[0]), out=indptr[1:])
        return Pattern.from_csr(indptr, self.cols[positions], self.shape)


def intern(pattern: Pattern) -> Pattern:
    """Return the canonical shared instance of an equal pattern."""
    with _LOCK:
        existing = _INTERNED.get(pattern.key)
        if existing is not None and existing == pattern:
            return existing
        _INTERNED[pattern.key] = pattern
        return pattern
