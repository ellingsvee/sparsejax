# sparsejax

Differentiable sparse linear algebra for JAX with static sparsity patterns. Sparse Cholesky runs on CHOLMOD on the CPU and on cuDSS on the GPU. Every operation works under `jit`, `vmap`, `grad` and `scan`. It is built for latent Gaussian models such as SPDE/GMRF likelihoods and Laplace approximations.

## Install

SuiteSparse must be installed on the system:

```
sudo apt install libsuitesparse-dev        # or: conda install -c conda-forge suitesparse
uv sync                                     # CPU only
uv sync --extra cuda                        # with the cuDSS GPU backend
```

CHOLMOD and the selected inverse use the system BLAS. Install an optimized one (for example `sudo apt install libopenblas-dev`) rather than the reference BLAS.

## Usage

```python
import jax, jax.numpy as jnp
import sparsejax as sj

a = sj.from_scipy(q_scipy)             # or sj.from_coo / sj.from_dense / sj.bmat / sj.from_asdex
f = sj.factor(a)                       # Cholesky of (A + A^T) / 2
x = f.solve(b)
ld = f.logdet()
var = f.diag_inverse()                 # marginal variances via the selected inverse

loss = lambda v: sj.logdet(a.with_values(v)) + b @ sj.solve(a.with_values(v), b)
jax.jit(jax.grad(loss))(a.values)
```

- `Pattern` is a static, content-hashed CSR structure. Equal patterns are shared, so they do not retrace and reuse one symbolic analysis.
- `SparseMatrix` is a pytree of `values` (traced, shape `(..., nnz)`) on a `Pattern` (static). It supports `+`, scalar `*`, `@`, `.T` and `todense()`.
- `sj.factor(A)` returns a `Factor` pytree. `solve`, `logdet`, `selected_inverse` and `diag_inverse` share one factorization within a trace.
- Gradients:
  - `solve` uses `lax.custom_linear_solve`, so derivatives of any order work in forward and reverse mode.
  - The gradient of `logdet` is the selected inverse, which is exact and computed with a supernodal C++ algorithm.
- The platform follows the input device, `jax.default_device`, or `SolverOptions(platform=...)`.
- `SolverOptions` also selects the CHOLMOD ordering and cuDSS algorithms.
- Interop: `from_scipy`/`to_scipy`, `from_bcoo`/`to_bcoo`, and `from_asdex` for sparse Hessians detected by asdex.

## Notes

- On the GPU, a `Factor` names a cuDSS factorization that lives with the compiled program. If that factorization has since been overwritten, the method refactorizes, so results are always for the factor's own values.
- On the GPU, the selected inverse (and therefore the `logdet` gradient) is computed on the host with CHOLMOD.
- XLA preallocates 75% of GPU memory, and cuDSS allocates its own. For large problems, lower `XLA_PYTHON_CLIENT_MEM_FRACTION`.
- Only symmetric positive definite matrices are supported for now. A supernodal LDL^T for symmetric indefinite systems is planned; it will give differentiable `log|det|` and inertia.

## Examples

```
uv run python examples/quickstart.py
uv run python -m examples.spde_likelihood.main [--device cpu|gpu]
uv run --extra asdex python -m examples.laplace_asdex.main
uv run python -m examples.benchmarks.main
```

Figures are written as PDF to `results/` next to each example.

## Tests

```
uv run --extra cuda --extra asdex pytest
```
