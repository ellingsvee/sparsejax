from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import numpy as np

from sparsejax import (
    SparseMatrix,
    backends,
    cholesky_solve_and_logdet,
    eye,
    spmv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--backend", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = jax.devices(args.device)[0]
    backend = (
        backends.select_backend(args.device, spd=True)
        if args.backend == "auto"
        else backends.require_backend(args.backend)
    )

    dense = np.asarray(
        [
            [4.0, -1.0, 0.0, 0.0],
            [-1.0, 4.0, -1.0, 0.0],
            [0.0, -1.0, 4.0, -1.0],
            [0.0, 0.0, -1.0, 3.0],
        ],
        dtype=np.float32,
    )

    # from_dense is convenient when the sparse pattern starts as a dense array.
    # Alternatively, the .from_coo method can be used to construct a sparse matrix from explicit row, column, and value arrays.
    base = jax.device_put(SparseMatrix.from_dense(dense), device)

    # Construct diagonal matrx and observations on the same device as the base matrix.
    identity = jax.device_put(eye(base.shape[0], dtype=base.dtype), device)
    observations = jax.device_put(
        jnp.asarray([0.2, -0.4, 0.1, 0.3], dtype=jnp.float32), device
    )

    # Example of a simple computation that updates the values of the sparse matrix.
    def covariance(log_scale: jax.Array) -> SparseMatrix:
        # Update only the values while retaining the static sparsity pattern.
        scaled = base.structure.with_data(jnp.exp(log_scale) * base.data)

        # Sparse addition supplies a fixed diagonal noise term.
        return scaled + 0.1 * identity

    def negative_log_likelihood(log_scale: jax.Array) -> jax.Array:
        matrix = covariance(log_scale)

        # The combined operation obtains both results from one factorization.
        solved, log_determinant = cholesky_solve_and_logdet(
            matrix, observations, backend=backend
        )
        return 0.5 * (log_determinant + observations @ solved)

    # Compile the complete objective and differentiate through the sparse solve.
    value_and_grad = jax.jit(jax.value_and_grad(negative_log_likelihood))

    # Example of computing the objective and its gradient with respect to a single scalar parameter.
    log_scale = jax.device_put(jnp.asarray(0.0, dtype=base.dtype), device)
    initial_value, gradient = value_and_grad(log_scale)

    # A single optimization step changes the matrix values, but not its structure.
    updated_log_scale = log_scale - 0.1 * gradient
    updated_value, _ = value_and_grad(updated_log_scale)
    fitted_covariance = covariance(updated_log_scale)

    # Sparse matrix-vector multiplication is also JIT-compatible and differentiable.
    covariance_times_observations = spmv(fitted_covariance, observations)

    print(f"device: {device}")
    print(f"backend: {backend}")
    print(f"matrix: {fitted_covariance}")
    print(f"initial objective: {initial_value}")
    print(f"gradient: {gradient}")
    print(f"updated objective: {updated_value}")
    print(f"covariance @ observations: {covariance_times_observations}")


if __name__ == "__main__":
    main()
