from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

import sparsejax as sj

jax.config.update("jax_enable_x64", True)


def laplacian(k: int) -> sp.csr_array:
    one = sp.diags_array(
        [-np.ones(k - 1), 2 * np.ones(k), -np.ones(k - 1)], offsets=[-1, 0, 1]
    )
    eye = sp.eye_array(k)
    return sp.csr_array(sp.kron(one, eye) + sp.kron(eye, one))


def main() -> None:
    a = sj.from_scipy(laplacian(30))
    shift = sj.eye(a.shape[0])
    b = jnp.ones(a.shape[0])

    def precision(t: jax.Array) -> sj.SparseMatrix:
        return a + jnp.exp(t) * shift

    f = sj.factor(precision(0.0))
    print("platform        :", f.plan.platform)
    print("logdet          :", f.logdet())
    print("residual        :", jnp.abs(precision(0.0) @ f.solve(b) - b).max())
    print("marginal vars   :", f.diag_inverse()[:3])

    def loss(t: jax.Array) -> jax.Array:
        g = sj.factor(precision(t))
        return g.logdet() + jnp.dot(b, g.solve(b))

    print("value and grad  :", jax.jit(jax.value_and_grad(loss))(0.0))
    print("vmap over shifts:", jax.jit(jax.vmap(loss))(jnp.linspace(-1.0, 1.0, 4)))

    cpu = sj.factor(precision(0.0), options=sj.SolverOptions(platform="cpu"))
    print("cpu logdet      :", cpu.logdet())


if __name__ == "__main__":
    main()
