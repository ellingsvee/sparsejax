from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property, partial

import jax
import jax.numpy as jnp
import numpy as np

from sparsejax.linalg import _native as native
from sparsejax.linalg.options import ORDERINGS, SolverOptions
from sparsejax.matrix import SparseMatrix
from sparsejax.ops import add, matmul
from sparsejax.pattern import Pattern


def _canonical_platform(name: str) -> str:
    if name == "cpu":
        return "cpu"
    if name in ("gpu", "cuda"):
        return "gpu"
    raise ValueError(f"unsupported platform {name!r}; sparsejax supports cpu and cuda")


def resolve_platform(values: jax.Array, options: SolverOptions) -> str:
    """Platform that runs the factorization of the given values."""
    if options.platform is not None:
        platform = options.platform
    elif isinstance(values, jax.Array) and not isinstance(values, jax.core.Tracer):
        platform = next(iter(values.devices())).platform
    else:
        device = jax.config.jax_default_device
        if device is None:
            platform = jax.default_backend()
        elif isinstance(device, str):
            platform = device
        else:
            platform = device.platform
    platform = _canonical_platform(platform)
    if platform == "gpu" and not native.has_cuda():
        raise RuntimeError("sparsejax was built without cuDSS; use platform='cpu'")
    return platform


def _on_platform(values: jax.Array, platform: str) -> jax.Array:
    if isinstance(values, jax.core.Tracer) or not isinstance(values, jax.Array):
        return values
    if _canonical_platform(next(iter(values.devices())).platform) == platform:
        return values
    return jax.device_put(values, jax.devices(platform)[0])


@dataclass(frozen=True)
class Plan:
    pattern: Pattern
    platform: str
    options: SolverOptions

    @cached_property
    def symbolic(self) -> native.Symbolic:
        return native.symbolic(self.pattern, ORDERINGS[self.options.ordering])

    @cached_property
    def upper(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        positions = self.pattern.upper_positions
        upper = self.pattern.select(positions)
        return (
            positions,
            upper.indptr.astype(np.int32),
            upper.indices.astype(np.int32),
        )

    @cached_property
    def cudss(self) -> native.CudssConfig:
        o = self.options
        return native.CudssConfig(
            matrix_type=native.SPD,
            reordering_alg=o.cudss_reordering_alg,
            factorization_alg=o.cudss_factorization_alg,
            solve_alg=o.cudss_solve_alg,
            ir_steps=o.cudss_ir_steps,
        )

    def gpu_system(self, s: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        positions, indptr, indices = self.upper
        return jnp.asarray(indptr), jnp.asarray(indices), s[..., positions]

    def factor(self, s: jax.Array) -> jax.Array:
        if self.platform == "cpu":
            return native.chol_factor(s, self.symbolic)
        return native.cudss_factor(*self.gpu_system(s), self.cudss)

    def solve(self, s: jax.Array, numeric: jax.Array, b: jax.Array) -> jax.Array:
        if self.platform == "cpu":
            return native.chol_solve(numeric, b, self.symbolic)
        indptr, indices, upper = self.gpu_system(s)
        return native.cudss_solve(indptr, indices, upper, numeric, b, self.cudss)

    def logdet(self, s: jax.Array, numeric: jax.Array) -> jax.Array:
        if self.platform == "cpu":
            return native.chol_logdet(numeric, self.symbolic)
        return native.cudss_logdet(*self.gpu_system(s), numeric, self.cudss)

    def selinv(self, s: jax.Array, numeric: jax.Array) -> jax.Array:
        if self.platform == "cpu":
            return native.chol_selinv(numeric, self.symbolic)
        return native.cudss_selinv(s, self.symbolic)


def _vmap_batch(fn: Callable, nbatch: int) -> Callable:
    for _ in range(nbatch):
        fn = jax.vmap(fn)
    return fn


def _solve_core(plan: Plan, s: jax.Array, numeric: jax.Array, b: jax.Array):
    frozen = jax.lax.stop_gradient(s)
    matrix = SparseMatrix(s, plan.pattern)
    return jax.lax.custom_linear_solve(
        partial(matmul, matrix),
        b,
        solve=lambda _, rhs: plan.solve(frozen, numeric, rhs),
        symmetric=True,
    )


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _logdet_core(plan: Plan, s: jax.Array, numeric: jax.Array) -> jax.Array:
    return plan.logdet(s, numeric)


@_logdet_core.defjvp
def _logdet_jvp(plan: Plan, primals, tangents):
    s, numeric = primals
    ds = tangents[0]
    value = plan.logdet(s, numeric)
    sigma = plan.selinv(s, numeric)
    return value, jnp.sum(sigma * ds, axis=-1)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Factor:
    """Cholesky factorization of the symmetric part of a sparse matrix.

    Create it with `factor`. On CPU `numeric` holds the supernodal CHOLMOD factor; on GPU
    it is a token naming the cuDSS factorization (stale tokens trigger a refactorization).
    """

    values: jax.Array
    numeric: jax.Array
    plan: Plan = field(metadata=dict(static=True))

    @property
    def pattern(self) -> Pattern:
        return self.plan.pattern

    @property
    def shape(self) -> tuple[int, int]:
        return self.plan.pattern.shape

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return self.values.shape[:-1]

    @property
    def dtype(self) -> np.dtype:
        return self.values.dtype

    @property
    def matrix(self) -> SparseMatrix:
        return SparseMatrix(self.values, self.plan.pattern)

    def solve(self, b: jax.Array) -> jax.Array:
        """Solve A x = b for b of shape (..., n) or (..., n, k) (leading dims = batch_shape)."""
        b = jnp.asarray(b, dtype=self.dtype)
        nbatch = len(self.batch_shape)
        n = self.shape[0]
        if b.shape[:nbatch] != self.batch_shape or b.ndim - nbatch not in (1, 2):
            raise ValueError(
                f"b must have shape {(*self.batch_shape, n)} or "
                f"{(*self.batch_shape, n, 'k')}, got {b.shape}"
            )
        if b.shape[nbatch] != n:
            raise ValueError(f"b has {b.shape[nbatch]} rows, expected {n}")
        vector = b.ndim - nbatch == 1
        rhs = b[..., None] if vector else b
        x = _vmap_batch(partial(_solve_core, self.plan), nbatch)(
            self.values, self.numeric, rhs
        )
        return x[..., 0] if vector else x

    def logdet(self) -> jax.Array:
        """log det A, differentiable through the selected inverse."""
        fn = _vmap_batch(partial(_logdet_core, self.plan), len(self.batch_shape))
        return fn(self.values, self.numeric)

    def selected_inverse(self) -> SparseMatrix:
        """Entries of the inverse on the sparsity pattern of A (not differentiable)."""
        fn = _vmap_batch(self.plan.selinv, len(self.batch_shape))
        sigma = fn(jax.lax.stop_gradient(self.values), self.numeric)
        return SparseMatrix(sigma, self.plan.pattern)

    def diag_inverse(self) -> jax.Array:
        """Diagonal of the inverse, e.g. marginal variances of a GMRF."""
        sigma = self.selected_inverse().values
        rows = self.plan.pattern.rows[self.plan.pattern.diag_positions]
        out = jnp.zeros((*self.batch_shape, self.shape[0]), dtype=sigma.dtype)
        return out.at[..., rows].set(sigma[..., self.plan.pattern.diag_positions])


def _symmetric_part(a: SparseMatrix) -> SparseMatrix:
    if a.shape[0] != a.shape[1]:
        raise ValueError(f"matrix must be square, got {a.shape}")
    values = a.values
    if not jnp.issubdtype(values.dtype, jnp.floating):
        values = values.astype(jnp.result_type(float))
    if values.dtype not in (jnp.float32, jnp.float64):
        raise TypeError(f"unsupported dtype {values.dtype}; use float32 or float64")
    a = SparseMatrix(values, a.pattern)
    if a.pattern.is_symmetric:
        perm = a.pattern.transpose_perm
        return SparseMatrix(0.5 * (values + values[..., perm]), a.pattern)
    return 0.5 * add(a, a.T)


def factor(
    a: SparseMatrix, *, assume: str = "spd", options: SolverOptions = SolverOptions()
) -> Factor:
    """Factorize the symmetric part (A + A^T) / 2 of a symmetric positive definite matrix."""
    if assume != "spd":
        raise NotImplementedError(f"assume={assume!r} is not supported yet; use 'spd'")
    native.register()
    sym = _symmetric_part(a)
    plan = Plan(sym.pattern, resolve_platform(sym.values, options), options)
    sym = SparseMatrix(_on_platform(sym.values, plan.platform), sym.pattern)
    numeric = _vmap_batch(plan.factor, sym.values.ndim - 1)(
        jax.lax.stop_gradient(sym.values)
    )
    return Factor(sym.values, numeric, plan)


def solve(
    a: SparseMatrix,
    b: jax.Array,
    *,
    assume: str = "spd",
    options: SolverOptions = SolverOptions(),
) -> jax.Array:
    """Solve A x = b with a sparse Cholesky factorization."""
    return factor(a, assume=assume, options=options).solve(b)


def logdet(
    a: SparseMatrix, *, assume: str = "spd", options: SolverOptions = SolverOptions()
) -> jax.Array:
    """log det A of a symmetric positive definite sparse matrix."""
    return factor(a, assume=assume, options=options).logdet()


def selected_inverse(
    a: SparseMatrix, *, assume: str = "spd", options: SolverOptions = SolverOptions()
) -> SparseMatrix:
    """Entries of A^{-1} on the sparsity pattern of A."""
    return factor(a, assume=assume, options=options).selected_inverse()
