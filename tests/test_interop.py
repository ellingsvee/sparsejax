import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sparsejax as sj
from helpers import random_sparse


def test_scipy_roundtrip() -> None:
    s = random_sparse(15, 12, 0.2, 0)
    a = sj.from_scipy(s.tocoo())
    np.testing.assert_allclose(sj.to_scipy(a).toarray(), s.toarray())


def test_bcoo_roundtrip() -> None:
    s = random_sparse(15, 12, 0.2, 1)
    a = sj.from_scipy(s)
    bcoo = sj.to_bcoo(a)
    np.testing.assert_allclose(bcoo.todense(), s.toarray())
    back = sj.from_bcoo(bcoo)
    assert back.pattern is a.pattern
    np.testing.assert_allclose(back.values, a.values)
    jitted = jax.jit(lambda m: sj.to_bcoo(m).todense())(a)
    np.testing.assert_allclose(jitted, s.toarray())


def test_asdex_hessian() -> None:
    asdex = pytest.importorskip("asdex")

    def f(x: jax.Array) -> jax.Array:
        return jnp.sum(x**4) + jnp.sum(x[1:] * x[:-1])

    x = jnp.linspace(0.5, 1.5, 8)
    coloring = asdex.hessian_coloring(f, x)
    compressed = asdex.compressed_hessian_from_coloring(f, coloring)(x)
    h = sj.from_asdex(asdex.decompress_data(compressed, coloring), coloring.sparsity)
    np.testing.assert_allclose(h.todense(), jax.hessian(f)(x), atol=1e-10)
