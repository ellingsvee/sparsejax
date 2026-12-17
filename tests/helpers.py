from __future__ import annotations

import numpy as np
import scipy.sparse as sp

import sparsejax as sj


def random_sparse(m: int, n: int, density: float, seed: int) -> sp.csr_array:
    rng = np.random.default_rng(seed)
    return sp.random_array((m, n), density=density, rng=rng, format="csr")


def random_spd(n: int, density: float, seed: int) -> sp.csr_array:
    a = random_sparse(n, n, density, seed)
    return sp.csr_array(a @ a.T + n * sp.eye_array(n))


def laplacian_2d(k: int) -> sp.csr_array:
    one = sp.diags_array(
        [-np.ones(k - 1), 2 * np.ones(k), -np.ones(k - 1)], offsets=[-1, 0, 1]
    )
    eye = sp.eye_array(k)
    return sp.csr_array(
        sp.kron(one, eye) + sp.kron(eye, one) + 0.1 * sp.eye_array(k * k)
    )


def as_matrix(a: sp.sparray) -> sj.SparseMatrix:
    return sj.from_scipy(a)
