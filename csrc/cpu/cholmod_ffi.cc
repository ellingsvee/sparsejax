#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "common.h"
#include "cpu/symbolic.h"
#include "cpu/handlers.h"

namespace sparsejax {

namespace {

struct BatchState {
  explicit BatchState(int64_t total, std::function<void(int64_t)> work)
      : total(total), work(std::move(work)) {}

  void Drain() {
    for (int64_t i = next.fetch_add(1); i < total; i = next.fetch_add(1)) {
      work(i);
      if (done.fetch_add(1) + 1 == total) {
        std::lock_guard<std::mutex> lock(mutex);
        cv.notify_all();
      }
    }
  }

  int64_t total;
  std::function<void(int64_t)> work;
  std::atomic<int64_t> next{0};
  std::atomic<int64_t> done{0};
  std::mutex mutex;
  std::condition_variable cv;
};

void ParallelFor(ffi::ThreadPool& pool, int64_t total, std::function<void(int64_t)> work) {
  if (total <= 1) {
    if (total == 1) work(0);
    return;
  }
  auto state = std::make_shared<BatchState>(total, std::move(work));
  const int64_t helpers = std::min<int64_t>(pool.num_threads(), total - 1);
  for (int64_t t = 0; t < helpers; ++t) pool.Schedule([state] { state->Drain(); });
  state->Drain();
  std::unique_lock<std::mutex> lock(state->mutex);
  state->cv.wait(lock, [&] { return state->done.load() == total; });
}

ffi::ErrorOr<std::shared_ptr<Symbolic>> Lookup(int64_t id) {
  auto symbolic = Symbolics().Get(id);
  if (!symbolic) return ffi::Unexpected(ffi::Error::InvalidArgument("unknown symbolic analysis id"));
  return symbolic;
}

ffi::Error CheckFloat(const ffi::AnyBuffer& buffer, const char* name) {
  if (!IsFloating(buffer.element_type())) {
    return ffi::Error::InvalidArgument(std::string(name) + " must be float32 or float64");
  }
  return ffi::Error::Success();
}

ffi::Error FactorImpl(ffi::ThreadPool pool, ffi::AnyBuffer values, ffi::Result<ffi::AnyBuffer> lx,
                      int64_t id) {
  auto symbolic = Lookup(id);
  if (symbolic.has_error()) return symbolic.error();
  const Symbolic& sym = **symbolic;
  if (auto err = CheckFloat(values, "values"); err.failure()) return err;
  const int64_t batch = BatchSize(values, 1);
  if (values.dimensions().back() != sym.nnz || lx->dimensions().back() != sym.xsize) {
    return ffi::Error::InvalidArgument("factor shape mismatch");
  }
  ParallelFor(pool, batch, [&](int64_t b) {
    std::vector<double> a(sym.nnz);
    std::vector<double> l(sym.xsize);
    ToDouble(values, b * sym.nnz, sym.nnz, a.data());
    Factorize(sym, a.data(), l.data());
    FromDouble(l.data(), b * sym.xsize, sym.xsize, *lx);
  });
  return ffi::Error::Success();
}

ffi::Error SolveImpl(ffi::ThreadPool pool, ffi::AnyBuffer lx, ffi::AnyBuffer rhs,
                     ffi::Result<ffi::AnyBuffer> x, int64_t id) {
  auto symbolic = Lookup(id);
  if (symbolic.has_error()) return symbolic.error();
  const Symbolic& sym = **symbolic;
  const auto dims = rhs.dimensions();
  if (dims.size() < 2 || dims[dims.size() - 2] != sym.n) {
    return ffi::Error::InvalidArgument("rhs must have shape (..., n, k)");
  }
  const int64_t n = sym.n;
  const int64_t k = dims.back();
  const int64_t batch = BatchSize(rhs, 2);
  ParallelFor(pool, batch, [&](int64_t b) {
    std::vector<double> l(sym.xsize);
    std::vector<double> rows(n * k);
    std::vector<double> cols(n * k);
    std::vector<double> out(n * k);
    ToDouble(lx, b * sym.xsize, sym.xsize, l.data());
    ToDouble(rhs, b * n * k, n * k, rows.data());
    for (int64_t i = 0; i < n; ++i) {
      for (int64_t j = 0; j < k; ++j) cols[j * n + i] = rows[i * k + j];
    }
    Solve(sym, l.data(), cols.data(), k, out.data());
    for (int64_t i = 0; i < n; ++i) {
      for (int64_t j = 0; j < k; ++j) rows[i * k + j] = out[j * n + i];
    }
    FromDouble(rows.data(), b * n * k, n * k, *x);
  });
  return ffi::Error::Success();
}

ffi::Error LogdetImpl(ffi::ThreadPool pool, ffi::AnyBuffer lx, ffi::Result<ffi::AnyBuffer> out,
                      int64_t id) {
  auto symbolic = Lookup(id);
  if (symbolic.has_error()) return symbolic.error();
  const Symbolic& sym = **symbolic;
  const int64_t batch = BatchSize(lx, 1);
  ParallelFor(pool, batch, [&](int64_t b) {
    std::vector<double> l(sym.xsize);
    ToDouble(lx, b * sym.xsize, sym.xsize, l.data());
    const double value = Logdet(sym, l.data());
    FromDouble(&value, b, 1, *out);
  });
  return ffi::Error::Success();
}

ffi::Error SelinvImpl(ffi::ThreadPool pool, ffi::AnyBuffer lx, ffi::Result<ffi::AnyBuffer> sigma,
                      int64_t id) {
  auto symbolic = Lookup(id);
  if (symbolic.has_error()) return symbolic.error();
  const Symbolic& sym = **symbolic;
  const int64_t batch = BatchSize(lx, 1);
  ParallelFor(pool, batch, [&](int64_t b) {
    std::vector<double> l(sym.xsize);
    std::vector<double> entries(sym.nnz);
    ToDouble(lx, b * sym.xsize, sym.xsize, l.data());
    SelectedInverse(sym, l.data(), entries.data());
    FromDouble(entries.data(), b * sym.nnz, sym.nnz, *sigma);
  });
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(CholFactor, FactorImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::ThreadPool>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Attr<int64_t>("symbolic"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(CholSolve, SolveImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::ThreadPool>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Attr<int64_t>("symbolic"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(CholLogdet, LogdetImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::ThreadPool>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Attr<int64_t>("symbolic"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(CholSelinv, SelinvImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::ThreadPool>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Attr<int64_t>("symbolic"));

}  // namespace sparsejax
