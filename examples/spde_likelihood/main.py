from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

import sparsejax as sj
from examples.common import (
    field_figure,
    matern_tau,
    results_dir,
    sample_gmrf,
    save,
    spde_grid,
)

jax.config.update("jax_enable_x64", True)


def marginal_loglik(theta, grid, obs_index, y):
    """Gaussian log marginal likelihood of y = x[obs_index] + noise for x ~ N(0, Q(theta)^-1)."""
    log_kappa, log_tau, log_sigma = theta[0], theta[1], theta[2]
    q = grid.precision(log_kappa, log_tau)
    noise = jnp.exp(-2.0 * log_sigma)
    data = jnp.zeros(grid.n).at[obs_index].set(noise)
    q_post = q + sj.diag(data)
    rhs = jnp.zeros(grid.n).at[obs_index].set(noise * y)
    prior = sj.factor(q)
    post = sj.factor(q_post)
    mu = post.solve(rhs)
    m = y.shape[0]
    quad = noise * jnp.sum(y**2) - jnp.dot(mu, rhs)
    return 0.5 * (
        prior.logdet()
        - post.logdet()
        - m * jnp.log(2.0 * jnp.pi)
        + 2.0 * m * jnp.log(jnp.sqrt(noise))
        - quad
    )


def posterior(theta, grid, obs_index, y):
    q = grid.precision(theta[0], theta[1])
    noise = jnp.exp(-2.0 * theta[2])
    q_post = q + sj.diag(jnp.zeros(grid.n).at[obs_index].set(noise))
    f = sj.factor(q_post)
    mean = f.solve(jnp.zeros(grid.n).at[obs_index].set(noise * y))
    return mean, jnp.sqrt(f.diag_inverse())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=int, default=60)
    parser.add_argument("--observations", type=int, default=600)
    parser.add_argument("--device", choices=["cpu", "gpu"], default=None)
    args = parser.parse_args()
    if args.device is not None:
        jax.config.update("jax_default_device", jax.devices(args.device)[0])

    out = results_dir(__file__)
    grid = spde_grid(args.grid)
    log_kappa = np.log(12.0)
    truth = np.array([log_kappa, matern_tau(log_kappa), np.log(0.3)])
    x = sample_gmrf(grid.precision(truth[0], truth[1]), seed=0)
    rng = np.random.default_rng(1)
    obs_index = jnp.asarray(rng.choice(grid.n, args.observations, replace=False))
    y = jnp.asarray(
        x[obs_index] + np.exp(truth[2]) * rng.standard_normal(args.observations)
    )

    objective = jax.jit(
        jax.value_and_grad(lambda t: -marginal_loglik(t, grid, obs_index, y))
    )
    objective(jnp.asarray(truth))
    start = time.perf_counter()
    result = minimize(
        lambda t: tuple(np.asarray(v) for v in objective(jnp.asarray(t))),
        x0=np.array([np.log(5.0), 0.0, 0.0]),
        jac=True,
        method="L-BFGS-B",
    )
    elapsed = time.perf_counter() - start
    print(f"n = {grid.n}, evaluations = {result.nfev}, time = {elapsed:.2f} s")
    print(f"true theta      = {truth.round(3)}")
    print(f"estimated theta = {result.x.round(3)}")

    kappas = np.linspace(np.log(4.0), np.log(30.0), 40)
    thetas = np.column_stack(
        [kappas, [matern_tau(k) for k in kappas], np.full_like(kappas, result.x[2])]
    )
    profile = jax.jit(jax.vmap(lambda t: marginal_loglik(t, grid, obs_index, y)))
    values = np.asarray(profile(jnp.asarray(thetas)))
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.plot(np.exp(kappas), values, color="tab:blue")
    ax.axvline(np.exp(truth[0]), color="black", linestyle="--", label="true")
    ax.axvline(np.exp(result.x[0]), color="tab:red", linestyle=":", label="estimate")
    ax.set_xscale("log")
    ax.set_xlabel("kappa")
    ax.set_ylabel("log marginal likelihood")
    ax.legend()
    save(fig, out / "profile_kappa")

    mean, std = jax.jit(lambda t: posterior(t, grid, obs_index, y))(
        jnp.asarray(result.x)
    )
    save(field_figure(x, grid.k, "latent field"), out / "latent_field")
    save(
        field_figure(np.asarray(mean), grid.k, "posterior mean"), out / "posterior_mean"
    )
    save(field_figure(np.asarray(std), grid.k, "posterior std"), out / "posterior_std")
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
