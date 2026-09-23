# sparsejax

Sparse operations for JAX, with CPU and GPU backends. Operations support automatic differentiation, subject to sparse-VJP restrictions, and JIT compilation. Sparse construction, arithmetic, and matrix-vector multiplication do not use the solver backends below. The backend choice applies to solves, factorizations, and log-determinants.


## Choosing a backend

| Backend | Device and execution | Best use | Limitations |
| --- | --- | --- | --- |
| `stiles` | CPU host callback | Preferred CPU backend for SPD solves and log-determinants, especially when values change but the sparsity pattern stays fixed. It reuses symbolic analysis and uses a selected inverse for log-determinant gradients. | SPD only (as`spsolve` requires `spd=True`). |
| `cholmod_takahashi` | CPU host callback | SPD problems where log-determinant gradients matter. Combines CHOLMOD with a Rust Takahashi selected inverse. | SPD only. Requires both CHOLMOD and the locally built Rust extension. |
| `cholmod` | CPU host callback | General-purpose CPU Cholesky solves and log-determinants for SPD matrices. | SPD only. Log-determinant gradients require solves for inverse columns and can be expensive. |
| `scipy` | CPU host callback | Portable baseline and non-SPD solves. Supports `method="lu"` and `method="cg"`. | Usually slower than specialized backends. Log-determinants require a positive determinant, and their gradients can be expensive. |
| `cudss_ffi` | GPU-native XLA FFI | Preferred GPU backend. Supports general solves, SPD solves, and log-determinants without host callbacks. | Must be built from source against a compatible JAX/CUDA stack. Log-determinant gradients require inverse-column solves and can be expensive. |
| `cudss` | GPU through a CPU host callback | Compatibility path when the native FFI extension cannot be used. | Transfers through the host, Log-determinants run through CPU CHOLMOD and therefore require the `cholmod` extra. |

Numerical factorizations should be shared whenever the matrix is unchanged, including in JIT-compiled code. `cholesky_solve_and_logdet` computes both outputs from one factorization, and passing a matrix of right-hand sides solves all columns together. Both approaches work with `jax.jit`. For eager workflows, `cholesky_factor` exposes a factor that can be called repeatedly, although that opaque factor object cannot itself be created inside a JIT-compiled function. If matrix values change, the numerical factorization must be updated. `matrix.structure.with_data(new_data)` preserves the sparsity pattern so supported backends can still reuse symbolic analysis.

Automatic backend selection for GPU solves and log-determinants requires `cudss_ffi`. sparsejax does not silently fall back to the callback or CPU backends. You can still request the compatibility path explicitly with `backend="cudss"`.

## Installation

Install the baseline package by cloning the repository and using `uv` to install it into your current environment

```bash
git clone git@github.com:ellingsvee/sparsejax.git
cd sparsejax
uv sync
```

Optional CPU backends are available as extras:

```bash
uv sync --extra "cholmod"
uv sync --extra "stiles"
```

Note that having installed sparsejax locally, you can also use it in other projects by adding it. Using `uv` this is done by
```bash
uv add ./path/to/sparsejax --extra cuda # add any extras you need
```

### Rust backend for `cholmod_takahashi`

The optional Rust backend computes the log-determinant gradient from CHOLMOD's Cholesky factor using the Takahashi selected-inverse recurrence instead of solving against all sparse columns. It is selected with `backend="cholmod_takahashi"`.

This backend needs both the `cholmod` extra (which installs `scikit-sparse`), and the `rust` extra. The rust code is built with `maturin`:

```bash
# Install the required backends
uv sync --extra cholmod --extra rust

# Build the Rust extension
uv run maturin develop --release
```

Verify that the extension is available with:

```bash
uv run python -c "import sparsejax.rust_backend; print('ok')"
```

### GPU and `cudss_ffi`

The native `cudss_ffi` extension must be built from source. It requires Linux, a CUDA 13 toolkit with `nvcc`, a compatible NVIDIA driver, and a working C++ compiler. From a sparsejax clone, build the extension with:

```bash
uv sync --extra cuda
uv build
```

The build locates cuDSS from the `nvidia-cudss-cu13` package installed by the `cuda` extra. If it is installed elsewhere, pass its root explicitly:

```bash
CMAKE_ARGS="-DSPARSEJAX_CUDSS_ROOT=/path/to/cudss" uv sync --extra cuda
```

Verify both the GPU installation and the native FFI handler with:

```bash
uv run python -c "import jax; from sparsejax import backends; print(jax.devices('gpu')); print(backends.backend_status('cudss_ffi'))"
```

The backend status must report `available=True`. To ensure an application never falls back, pass `backend="cudss_ffi"` to solves and log-determinant operations.

If the status is unavailable after changing JAX or the CUDA build dependencies, force `uv` to rebuild the extension

```bash
uv sync --extra cuda --reinstall-package sparsejax
```

## Quickstart example

[`examples/quickstart.py`](examples/quickstart.py) demonstrates sparse construction and arithmetic, matrix-vector multiplication, solving, log-determinants, automatic differentiation, JIT compilation, device placement, and backend selection.

Run it on the CPU with automatic backend selection:

```bash
uv run python examples/quickstart.py
```

Run it on a GPU with the required backend

```bash
uv run python examples/quickstart.py --device gpu --backend cudss_ffi
```

Use `--backend scipy`, `cholmod`, `cholmod_takahashi`, `stiles`, or `cudss` to request another installed backend explicitly.