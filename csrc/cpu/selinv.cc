#include <algorithm>
#include <vector>

#define SUITESPARSE_BLAS_DEFINITIONS
#include "SuiteSparse_config.h"
#include "cpu/symbolic.h"

namespace sparsejax {

void SelectedInverse(const Symbolic& symbolic, const double* lx, double* sigma_entries) {
  const int64_t nsuper = symbolic.nsuper;
  const int64_t* super = symbolic.super;
  const int64_t* pi = symbolic.pi;
  const int64_t* px = symbolic.px;
  const int64_t* s = symbolic.s;
  std::vector<double> sigma(symbolic.xsize, 0.0);
  std::vector<int64_t> position(symbolic.n, -1);
  const int64_t max_rows = symbolic.max_rows;
  std::vector<double> u(max_rows * max_rows);
  std::vector<double> srr(max_rows * max_rows);
  std::vector<double> srk(max_rows * max_rows);
  std::vector<double> linv(max_rows * max_rows);
  const double one = 1.0;
  const double minus_one = -1.0;
  const double zero = 0.0;
  bool ok = true;

  for (int64_t k = nsuper - 1; k >= 0; --k) {
    const int64_t first = super[k];
    const int64_t ncols = super[k + 1] - first;
    const int64_t nrows = pi[k + 1] - pi[k];
    const int64_t noff = nrows - ncols;
    const int64_t* rows = s + pi[k];
    const double* lkk = lx + px[k];
    double* out = sigma.data() + px[k];

    std::fill(linv.begin(), linv.begin() + ncols * ncols, 0.0);
    for (int64_t j = 0; j < ncols; ++j) linv[j * ncols + j] = 1.0;
    SUITESPARSE_BLAS_dtrsm("L", "L", "N", "N", ncols, ncols, &one, lkk, nrows, linv.data(), ncols,
                           ok);
    SUITESPARSE_BLAS_dsyrk("L", "T", ncols, ncols, &one, linv.data(), ncols, &zero, out, nrows, ok);

    if (noff > 0) {
      const int64_t* off_rows = rows + ncols;
      for (int64_t j = 0; j < ncols; ++j) {
        std::copy(lkk + j * nrows + ncols, lkk + (j + 1) * nrows, u.data() + j * noff);
      }
      SUITESPARSE_BLAS_dtrsm("R", "L", "N", "N", noff, ncols, &one, lkk, nrows, u.data(), noff, ok);

      int64_t c = 0;
      while (c < noff) {
        const int64_t owner = symbolic.col_to_super[off_rows[c]];
        const int64_t owner_first = super[owner];
        const int64_t owner_rows = pi[owner + 1] - pi[owner];
        const int64_t* owner_s = s + pi[owner];
        for (int64_t r = 0; r < owner_rows; ++r) position[owner_s[r]] = r;
        const double* owner_sigma = sigma.data() + px[owner];
        int64_t end = c;
        while (end < noff && symbolic.col_to_super[off_rows[end]] == owner) ++end;
        for (int64_t jc = c; jc < end; ++jc) {
          const double* column = owner_sigma + (off_rows[jc] - owner_first) * owner_rows;
          for (int64_t ic = jc; ic < noff; ++ic) {
            const double value = column[position[off_rows[ic]]];
            srr[jc * noff + ic] = value;
            srr[ic * noff + jc] = value;
          }
        }
        for (int64_t r = 0; r < owner_rows; ++r) position[owner_s[r]] = -1;
        c = end;
      }

      SUITESPARSE_BLAS_dgemm("N", "N", noff, ncols, noff, &minus_one, srr.data(), noff, u.data(),
                             noff, &zero, srk.data(), noff, ok);
      SUITESPARSE_BLAS_dgemm("T", "N", ncols, ncols, noff, &minus_one, u.data(), noff, srk.data(),
                             noff, &one, out, nrows, ok);
      for (int64_t j = 0; j < ncols; ++j) {
        std::copy(srk.data() + j * noff, srk.data() + (j + 1) * noff, out + j * nrows + ncols);
      }
    }
  }

  for (int64_t p = 0; p < symbolic.nnz; ++p) sigma_entries[p] = sigma[symbolic.entry_index[p]];
}

}  // namespace sparsejax
