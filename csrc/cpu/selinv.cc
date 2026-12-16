#include <algorithm>
#include <limits>
#include <vector>

#define SUITESPARSE_BLAS_DEFINITIONS
#include "SuiteSparse_config.h"
#include "cpu/symbolic.h"

extern "C" {
void SUITESPARSE_BLAS(dtrtri, DTRTRI)(const char* uplo, const char* diag,
                                      const SUITESPARSE_BLAS_INT* n, double* a,
                                      const SUITESPARSE_BLAS_INT* lda, SUITESPARSE_BLAS_INT* info);
void SUITESPARSE_BLAS(dlauum, DLAUUM)(const char* uplo, const SUITESPARSE_BLAS_INT* n, double* a,
                                      const SUITESPARSE_BLAS_INT* lda, SUITESPARSE_BLAS_INT* info);
void SUITESPARSE_BLAS(dtrmm, DTRMM)(const char* side, const char* uplo, const char* transa,
                                    const char* diag, const SUITESPARSE_BLAS_INT* m,
                                    const SUITESPARSE_BLAS_INT* n, const double* alpha,
                                    const double* a, const SUITESPARSE_BLAS_INT* lda, double* b,
                                    const SUITESPARSE_BLAS_INT* ldb);
void SUITESPARSE_BLAS(dsymm, DSYMM)(const char* side, const char* uplo,
                                    const SUITESPARSE_BLAS_INT* m, const SUITESPARSE_BLAS_INT* n,
                                    const double* alpha, const double* a,
                                    const SUITESPARSE_BLAS_INT* lda, const double* b,
                                    const SUITESPARSE_BLAS_INT* ldb, const double* beta, double* c,
                                    const SUITESPARSE_BLAS_INT* ldc);
}

namespace sparsejax {

namespace {

using BlasInt = SUITESPARSE_BLAS_INT;

bool InvertLower(int64_t n, double* a, int64_t lda) {
  const BlasInt bn = static_cast<BlasInt>(n);
  const BlasInt blda = static_cast<BlasInt>(lda);
  BlasInt info = 0;
  SUITESPARSE_BLAS(dtrtri, DTRTRI)("L", "N", &bn, a, &blda, &info);
  return info == 0;
}

bool LowerGram(int64_t n, double* a, int64_t lda) {
  const BlasInt bn = static_cast<BlasInt>(n);
  const BlasInt blda = static_cast<BlasInt>(lda);
  BlasInt info = 0;
  SUITESPARSE_BLAS(dlauum, DLAUUM)("L", &bn, a, &blda, &info);
  return info == 0;
}

void TimesLower(int64_t m, int64_t n, const double* a, int64_t lda, double* b, int64_t ldb) {
  const BlasInt bm = static_cast<BlasInt>(m);
  const BlasInt bn = static_cast<BlasInt>(n);
  const BlasInt blda = static_cast<BlasInt>(lda);
  const BlasInt bldb = static_cast<BlasInt>(ldb);
  const double one = 1.0;
  SUITESPARSE_BLAS(dtrmm, DTRMM)("R", "L", "N", "N", &bm, &bn, &one, a, &blda, b, &bldb);
}

void SymmetricTimes(int64_t m, int64_t n, double alpha, const double* a, int64_t lda,
                    const double* b, int64_t ldb, double* c, int64_t ldc) {
  const BlasInt bm = static_cast<BlasInt>(m);
  const BlasInt bn = static_cast<BlasInt>(n);
  const BlasInt blda = static_cast<BlasInt>(lda);
  const BlasInt bldb = static_cast<BlasInt>(ldb);
  const BlasInt bldc = static_cast<BlasInt>(ldc);
  const double zero = 0.0;
  SUITESPARSE_BLAS(dsymm, DSYMM)("L", "L", &bm, &bn, &alpha, a, &blda, b, &bldb, &zero, c, &bldc);
}

}  // namespace

bool SelectedInverse(const Symbolic& symbolic, const double* lx, double* sigma,
                     double* sigma_entries) {
  const int64_t* super = symbolic.super;
  const int64_t* pi = symbolic.pi;
  const int64_t* px = symbolic.px;
  const int64_t* s = symbolic.s;
  std::vector<int64_t> position(symbolic.n, -1);
  auto panel = Uninitialized(symbolic.max_panel);
  auto update = Uninitialized(symbolic.max_update);
  double* u = panel.get();
  double* srr = update.get();
  const double minus_one = -1.0;
  const double one = 1.0;
  bool ok = true;

  for (int64_t k = symbolic.nsuper - 1; k >= 0; --k) {
    const int64_t first = super[k];
    const int64_t ncols = super[k + 1] - first;
    const int64_t nrows = pi[k + 1] - pi[k];
    const int64_t noff = nrows - ncols;
    const int64_t* off_rows = s + pi[k] + ncols;
    const double* source = lx + px[k];
    double* out = sigma + px[k];

    for (int64_t j = 0; j < ncols; ++j) {
      std::copy(source + j * nrows + ncols, source + (j + 1) * nrows, u + j * noff);
      std::fill(out + j * nrows, out + j * nrows + j, 0.0);
      if (source != out) std::copy(source + j * nrows + j, source + j * nrows + ncols,
                                   out + j * nrows + j);
    }
    ok = InvertLower(ncols, out, nrows) && ok;
    if (noff == 0) {
      ok = LowerGram(ncols, out, nrows) && ok;
      continue;
    }
    TimesLower(noff, ncols, out, nrows, u, noff);
    ok = LowerGram(ncols, out, nrows) && ok;

    int64_t c = 0;
    while (c < noff) {
      const int64_t owner = symbolic.col_to_super[off_rows[c]];
      const int64_t owner_first = super[owner];
      const int64_t owner_rows = pi[owner + 1] - pi[owner];
      const int64_t* owner_s = s + pi[owner];
      for (int64_t r = 0; r < owner_rows; ++r) position[owner_s[r]] = r;
      const double* owner_sigma = sigma + px[owner];
      int64_t end = c;
      while (end < noff && symbolic.col_to_super[off_rows[end]] == owner) ++end;
      for (int64_t jc = c; jc < end; ++jc) {
        const double* column = owner_sigma + (off_rows[jc] - owner_first) * owner_rows;
        double* target = srr + jc * noff;
        for (int64_t ic = jc; ic < noff; ++ic) target[ic] = column[position[off_rows[ic]]];
      }
      for (int64_t r = 0; r < owner_rows; ++r) position[owner_s[r]] = -1;
      c = end;
    }

    SymmetricTimes(noff, ncols, -1.0, srr, noff, u, noff, out + ncols, nrows);
    SUITESPARSE_BLAS_dgemm("T", "N", ncols, ncols, noff, &minus_one, u, noff, out + ncols, nrows,
                           &one, out, nrows, ok);
  }

  if (!ok) {
    std::fill(sigma_entries, sigma_entries + symbolic.nnz,
              std::numeric_limits<double>::quiet_NaN());
    return false;
  }
  for (int64_t p = 0; p < symbolic.nnz; ++p) sigma_entries[p] = sigma[symbolic.entry_index[p]];
  return true;
}

}  // namespace sparsejax
