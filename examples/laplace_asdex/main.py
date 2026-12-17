from __future__ import annotations

import argparse
import time

import asdex
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

import sparsejax as sj
from examples.common import field_figure, results_dir, sample_gmrf, save, spde_grid

jax.config.update("jax_enable_x64", True)

NEWTON_STEPS = 12


def log_tau(log_kappa, log_variance):
    return -0.5 * (jnp.log(4.0 * jnp.pi) + log_variance) - log_kappa


def negative_log_joint(x, theta, grid, y):
    """-log p(y, x | theta) up to constants, for Poisson counts with log intensity beta + x."""
    log_kappa, log_variance, beta = theta
    q = grid.precision(log_kappa, log_tau(log_kappa, log_variance))
    eta = beta + x
    return 0.5 * jnp.dot(x, q @ x) + jnp.sum(jnp.exp(eta) - y * eta)


def make_laplace(grid, y, coloring):
    def hessian(x, theta):
        fn = asdex.compressed_hessian_from_coloring(
            lambda z: negative_log_joint(z, theta, grid, y), coloring
        )
        return sj.from_asdex(asdex.decompress_data(fn(x), coloring), coloring.sparsity)

    def mode(theta):
        def step(x, _):
            gradient = jax.grad(negative_log_joint)(x, theta, grid, y)
            return x - sj.factor(hessian(x, theta)).solve(gradient), None

        return jax.lax.scan(step, jnp.zeros(grid.n), length=NEWTON_STEPS)[0]

    def log_marginal(theta):
        """Laplace approximation of log p(y | theta) (without the y! constant)."""
        x = mode(theta)
        q = grid.precision(theta[0], log_tau(theta[0], theta[1]))
        return (
            -negative_log_joint(x, theta, grid, y)
            + 0.5 * sj.logdet(q)
            - 0.5 * sj.logdet(hessian(x, theta))
        )

    return mode, log_marginal


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=int, default=50)
    parser.add_argument("--device", choices=["cpu", "gpu"], default=None)
    args = parser.parse_args()
    if args.device is not None:
        jax.config.update("jax_default_device", jax.devices(args.device)[0])

    out = results_dir(__file__)
    grid = spde_grid(args.grid)
    truth = np.array([np.log(10.0), np.log(0.5), 1.0])
    x = sample_gmrf(
        grid.precision(truth[0], float(log_tau(truth[0], truth[1]))), seed=3
    )
    rng = np.random.default_rng(4)
    y = jnp.asarray(rng.poisson(np.exp(truth[2] + x)).astype(float))

    coloring = asdex.hessian_coloring(
        lambda z: negative_log_joint(z, jnp.asarray(truth), grid, y), jnp.zeros(grid.n)
    )
    print(coloring)
    mode, log_marginal = make_laplace(grid, y, coloring)

    objective = jax.jit(jax.value_and_grad(lambda t: -log_marginal(t)))
    objective(jnp.asarray(truth))
    start = time.perf_counter()
    result = minimize(
        lambda t: tuple(np.asarray(v) for v in objective(jnp.asarray(t))),
        x0=np.array([np.log(4.0), 0.0, 0.0]),
        jac=True,
        method="L-BFGS-B",
    )
    elapsed = time.perf_counter() - start
    print(f"n = {grid.n}, evaluations = {result.nfev}, time = {elapsed:.2f} s")
    print(f"true theta      = {truth.round(3)}")
    print(f"estimated theta = {result.x.round(3)}")

    kappas = np.linspace(np.log(3.0), np.log(40.0), 30)
    thetas = np.column_stack(
        [kappas, np.full_like(kappas, result.x[1]), np.full_like(kappas, result.x[2])]
    )
    profile = np.asarray(jax.jit(jax.vmap(log_marginal))(jnp.asarray(thetas)))
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.plot(np.exp(kappas), profile, color="tab:blue")
    ax.axvline(np.exp(truth[0]), color="black", linestyle="--", label="true")
    ax.axvline(np.exp(result.x[0]), color="tab:red", linestyle=":", label="estimate")
    ax.set_xscale("log")
    ax.set_xlabel("kappa")
    ax.set_ylabel("Laplace log marginal likelihood")
    ax.legend()
    save(fig, out / "profile_kappa")

    x_mode = np.asarray(jax.jit(mode)(jnp.asarray(result.x)))
    save(field_figure(np.asarray(y), grid.k, "counts"), out / "counts")
    save(
        field_figure(truth[2] + x, grid.k, "true log intensity"),
        out / "true_log_intensity",
    )
    save(
        field_figure(result.x[2] + x_mode, grid.k, "mode log intensity"),
        out / "mode_log_intensity",
    )
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
