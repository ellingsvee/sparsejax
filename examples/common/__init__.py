from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp

import sparsejax as sj


@dataclass(frozen=True)
class SpdeGrid:
    """Matern (alpha = 2) SPDE precision pieces on a regular k x k grid of the unit square."""

    k: int
    c: sj.SparseMatrix
    g: sj.SparseMatrix
    gg: sj.SparseMatrix

    @property
    def n(self) -> int:
        return self.k * self.k

    @property
    def h(self) -> float:
        return 1.0 / (self.k - 1)

    def precision(self, log_kappa: jax.Array, log_tau: jax.Array) -> sj.SparseMatrix:
        """Q = tau^2 (kappa^4 C + 2 kappa^2 G + G C^-1 G)."""
        kappa2 = jnp.exp(2.0 * log_kappa)
        tau2 = jnp.exp(2.0 * log_tau)
        q = kappa2**2 * self.c + 2.0 * kappa2 * self.g + self.gg
        return tau2 * q

    def coordinates(self) -> np.ndarray:
        t = np.linspace(0.0, 1.0, self.k)
        xx, yy = np.meshgrid(t, t, indexing="ij")
        return np.column_stack([xx.ravel(), yy.ravel()])


def spde_grid(k: int) -> SpdeGrid:
    """Finite-difference SPDE matrices with lumped mass C = h^2 I and Neumann boundaries."""
    h = 1.0 / (k - 1)
    main = 2.0 * np.ones(k)
    main[[0, -1]] = 1.0
    one = sp.diags_array([-np.ones(k - 1), main, -np.ones(k - 1)], offsets=[-1, 0, 1])
    eye = sp.eye_array(k)
    g = sp.csr_array(sp.kron(one, eye) + sp.kron(eye, one))
    c = sp.csr_array(h * h * sp.eye_array(k * k))
    gg = sp.csr_array(g @ g / (h * h))
    return SpdeGrid(k, sj.from_scipy(c), sj.from_scipy(g), sj.from_scipy(gg))


def matern_tau(log_kappa: float, variance: float = 1.0) -> float:
    """log tau giving the requested marginal variance in two dimensions."""
    return float(-0.5 * np.log(4.0 * np.pi * variance) - log_kappa)


def sample_gmrf(q: sj.SparseMatrix, seed: int) -> np.ndarray:
    """Exact sample from N(0, Q^-1) via a dense Cholesky factor (for small examples)."""
    dense = np.asarray(q.todense())
    chol = np.linalg.cholesky(0.5 * (dense + dense.T))
    z = np.random.default_rng(seed).standard_normal(dense.shape[0])
    return np.linalg.solve(chol.T, z)


def results_dir(file: str) -> Path:
    path = Path(file).resolve().parent / "results"
    path.mkdir(exist_ok=True)
    return path


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def field_figure(values: np.ndarray, k: int, label: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    image = ax.imshow(values.reshape(k, k).T, origin="lower", extent=(0, 1, 0, 1))
    fig.colorbar(image, ax=ax, label=label)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return fig
