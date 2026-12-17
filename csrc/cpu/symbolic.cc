#include "cpu/symbolic.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace sparsejax {

CholmodCommon::CholmodCommon() {
  cholmod_l_start(&common_);
  common_.supernodal = CHOLMOD_SUPERNODAL;
  common_.print = 0;
  common_.error_handler = nullptr;
  common_.quick_return_if_not_posdef = 1;
}

CholmodCommon::~CholmodCommon() { cholmod_l_finish(&common_); }

cholmod_common* ThreadCommon() {
  thread_local CholmodCommon common;
  return common.get();
}

Symbolic::~Symbolic() {
  if (factor != nullptr) cholmod_l_free_factor(&factor, ThreadCommon());
}

Registry<Symbolic>& Symbolics() {
  static Registry<Symbolic> registry;
  return registry;
}

static cholmod_sparse LowerView(const Symbolic& symbolic, const double* values) {
  cholmod_sparse a;
  std::memset(&a, 0, sizeof(a));
  a.nrow = static_cast<size_t>(symbolic.n);
  a.ncol = static_cast<size_t>(symbolic.n);
  a.nzmax = static_cast<size_t>(symbolic.nnz);
  a.p = const_cast<int64_t*>(symbolic.ap.data());
  a.i = const_cast<int64_t*>(symbolic.ai.data());
  a.x = const_cast<double*>(values);
  a.stype = -1;
  a.itype = CHOLMOD_LONG;
  a.xtype = values == nullptr ? CHOLMOD_PATTERN : CHOLMOD_REAL;
  a.dtype = CHOLMOD_DOUBLE;
  a.sorted = 1;
  a.packed = 1;
  return a;
}

static void ApplyOrdering(cholmod_common* common, int ordering) {
  if (ordering < 0) {
    common->nmethods = 0;
    return;
  }
  common->nmethods = 1;
  common->method[0].ordering = ordering;
}

std::shared_ptr<Symbolic> Analyze(const int64_t* indptr, const int64_t* indices, int64_t n,
                                  int ordering) {
  auto symbolic = std::make_shared<Symbolic>();
  symbolic->n = n;
  symbolic->nnz = indptr[n];
  symbolic->ap.assign(indptr, indptr + n + 1);
  symbolic->ai.assign(indices, indices + symbolic->nnz);
  cholmod_common* common = ThreadCommon();
  const int saved_nmethods = common->nmethods;
  const int saved_ordering = common->method[0].ordering;
  ApplyOrdering(common, ordering);
  cholmod_sparse a = LowerView(*symbolic, nullptr);
  symbolic->factor = cholmod_l_analyze(&a, common);
  common->nmethods = saved_nmethods;
  common->method[0].ordering = saved_ordering;
  if (symbolic->factor == nullptr || !symbolic->factor->is_super) {
    throw std::runtime_error("CHOLMOD supernodal analysis failed");
  }
  cholmod_factor* f = symbolic->factor;
  symbolic->nsuper = static_cast<int64_t>(f->nsuper);
  symbolic->xsize = static_cast<int64_t>(f->xsize);
  symbolic->super = static_cast<const int64_t*>(f->super);
  symbolic->pi = static_cast<const int64_t*>(f->pi);
  symbolic->px = static_cast<const int64_t*>(f->px);
  symbolic->s = static_cast<const int64_t*>(f->s);
  symbolic->perm = static_cast<const int64_t*>(f->Perm);
  symbolic->col_to_super.assign(n, 0);
  for (int64_t k = 0; k < symbolic->nsuper; ++k) {
    for (int64_t j = symbolic->super[k]; j < symbolic->super[k + 1]; ++j) {
      symbolic->col_to_super[j] = k;
    }
    const int64_t ncols = symbolic->super[k + 1] - symbolic->super[k];
    const int64_t noff = symbolic->pi[k + 1] - symbolic->pi[k] - ncols;
    symbolic->max_panel = std::max(symbolic->max_panel, noff * ncols);
    symbolic->max_update = std::max(symbolic->max_update, noff * noff);
  }
  std::vector<int64_t> inverse(n);
  for (int64_t k = 0; k < n; ++k) inverse[symbolic->perm[k]] = k;
  symbolic->entry_index.resize(symbolic->nnz);
  for (int64_t col = 0; col < n; ++col) {
    for (int64_t p = indptr[col]; p < indptr[col + 1]; ++p) {
      const int64_t a = inverse[indices[p]];
      const int64_t b = inverse[col];
      const int64_t row = std::max(a, b);
      const int64_t column = std::min(a, b);
      const int64_t k = symbolic->col_to_super[column];
      const int64_t* first = symbolic->s + symbolic->pi[k];
      const int64_t* last = symbolic->s + symbolic->pi[k + 1];
      const int64_t* found = std::lower_bound(first, last, row);
      if (found == last || *found != row) {
        throw std::runtime_error("entry missing from the supernodal structure");
      }
      const int64_t nrows = last - first;
      symbolic->entry_index[p] =
          symbolic->px[k] + (column - symbolic->super[k]) * nrows + (found - first);
    }
  }
  return symbolic;
}

bool Factorize(const Symbolic& symbolic, const double* values, double* lx) {
  cholmod_common* common = ThreadCommon();
  cholmod_factor view = *symbolic.factor;
  view.x = lx;
  view.xtype = CHOLMOD_REAL;
  view.dtype = CHOLMOD_DOUBLE;
  view.is_ll = 1;
  view.minor = 0;
  cholmod_sparse a = LowerView(symbolic, values);
  cholmod_l_factorize(&a, &view, common);
  const bool ok = common->status == CHOLMOD_OK && view.x == lx &&
                  view.minor == static_cast<size_t>(symbolic.n);
  if (!ok) std::fill(lx, lx + symbolic.xsize, std::numeric_limits<double>::quiet_NaN());
  common->status = CHOLMOD_OK;
  return ok;
}

void Solve(const Symbolic& symbolic, const double* lx, const double* rhs, int64_t nrhs,
           double* out) {
  cholmod_common* common = ThreadCommon();
  cholmod_factor view = *symbolic.factor;
  view.x = const_cast<double*>(lx);
  view.xtype = CHOLMOD_REAL;
  view.dtype = CHOLMOD_DOUBLE;
  view.is_ll = 1;
  view.minor = static_cast<size_t>(symbolic.n);
  cholmod_dense b;
  std::memset(&b, 0, sizeof(b));
  b.nrow = static_cast<size_t>(symbolic.n);
  b.ncol = static_cast<size_t>(nrhs);
  b.nzmax = b.nrow * b.ncol;
  b.d = b.nrow;
  b.x = const_cast<double*>(rhs);
  b.xtype = CHOLMOD_REAL;
  b.dtype = CHOLMOD_DOUBLE;
  cholmod_dense* x = cholmod_l_solve(CHOLMOD_A, &view, &b, common);
  if (x == nullptr) {
    std::fill(out, out + symbolic.n * nrhs, std::numeric_limits<double>::quiet_NaN());
    common->status = CHOLMOD_OK;
    return;
  }
  std::memcpy(out, x->x, sizeof(double) * symbolic.n * nrhs);
  cholmod_l_free_dense(&x, common);
}

double Logdet(const Symbolic& symbolic, const double* lx) {
  double total = 0.0;
  for (int64_t k = 0; k < symbolic.nsuper; ++k) {
    const int64_t ncols = symbolic.super[k + 1] - symbolic.super[k];
    const int64_t nrows = symbolic.pi[k + 1] - symbolic.pi[k];
    const double* block = lx + symbolic.px[k];
    for (int64_t j = 0; j < ncols; ++j) total += std::log(block[j * nrows + j]);
  }
  return 2.0 * total;
}

}  // namespace sparsejax
