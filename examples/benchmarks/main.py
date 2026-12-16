from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Callable

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import sparsejax as sj
from examples.common import matern_tau, results_dir, save, spde_grid

jax.config.update("jax_enable_x64", True)


def timed(fn: Callable, *args, repeats: int) -> float:
    jax.block_until_ready(fn(*args))
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(fn(*args))
        samples.append(time.perf_counter() - start)
    return float(np.median(samples))


def sparse_loss(grid):
    def loss(theta):
        f = sj.factor(grid.precision(theta[0], theta[1]))
        return f.logdet() - jnp.sum(f.solve(jnp.ones(grid.n)))

    return jax.jit(jax.value_and_grad(loss))


def dense_loss(grid):
    def loss(theta):
        q = grid.precision(theta[0], theta[1]).todense()
        return jnp.linalg.slogdet(q)[1] - jnp.sum(jnp.linalg.solve(q, jnp.ones(grid.n)))

    return jax.jit(jax.value_and_grad(loss))


def selected_inverse(grid):
    return jax.jit(
        lambda theta: sj.factor(grid.precision(theta[0], theta[1])).diag_inverse()
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[20, 40, 70, 100, 150, 200, 300]
    )
    parser.add_argument("--dense-limit", type=int, default=5000)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    devices = {"cpu": jax.devices("cpu")[0]}
    if sj.linalg._native.has_cuda() and jax.devices()[0].platform == "gpu":
        devices["gpu"] = jax.devices("gpu")[0]

    out = results_dir(__file__)
    rows = []
    for k in args.sizes:
        grid = spde_grid(k)
        theta = jnp.array([np.log(10.0), matern_tau(np.log(10.0))])
        for name, device in devices.items():
            with jax.default_device(device):
                rows.append(
                    (
                        "sparse",
                        name,
                        "loss_grad",
                        grid.n,
                        timed(sparse_loss(grid), theta, repeats=args.repeats),
                    )
                )
                rows.append(
                    (
                        "sparse",
                        name,
                        "diag_inverse",
                        grid.n,
                        timed(selected_inverse(grid), theta, repeats=args.repeats),
                    )
                )
                if grid.n <= args.dense_limit:
                    rows.append(
                        (
                            "dense",
                            name,
                            "loss_grad",
                            grid.n,
                            timed(dense_loss(grid), theta, repeats=args.repeats),
                        )
                    )
        print(f"n = {grid.n} done")

    with open(out / "timings.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "device", "task", "n", "seconds"])
        writer.writerows(rows)

    for task, ylabel in [
        ("loss_grad", "logdet + solve, value and gradient [s]"),
        ("diag_inverse", "factor + diagonal of inverse [s]"),
    ]:
        fig, ax = plt.subplots(figsize=(4.8, 3.4))
        for method in ("sparse", "dense"):
            for device in devices:
                points = sorted(
                    (n, s)
                    for m, d, t, n, s in rows
                    if (m, d, t) == (method, device, task)
                )
                if points:
                    n, s = zip(*points)
                    ax.plot(
                        n,
                        s,
                        marker="o",
                        linestyle="-" if method == "sparse" else "--",
                        label=f"{method} {device}",
                    )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("n")
        ax.set_ylabel(ylabel)
        ax.legend()
        save(fig, out / task)
    print(f"results written to {out}")


if __name__ == "__main__":
    main()
