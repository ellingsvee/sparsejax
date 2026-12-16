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

extern "C" {
int openblas_get_num_threads(void) __attribute__((weak));
void openblas_set_num_threads(int) __attribute__((weak));
int mkl_set_num_threads_local(int) __attribute__((weak));
}

namespace sparsejax {

namespace {

class SerialBlas {
 public:
  SerialBlas() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (active_++ == 0 && openblas_get_num_threads != nullptr &&
        openblas_set_num_threads != nullptr) {
      saved_ = openblas_get_num_threads();
      if (saved_ > 1) openblas_set_num_threads(1);
    }
  }
  ~SerialBlas() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (--active_ == 0 && saved_ > 1) openblas_set_num_threads(saved_);
    if (active_ == 0) saved_ = 0;
  }
  SerialBlas(const SerialBlas&) = delete;
  SerialBlas& operator=(const SerialBlas&) = delete;

 private:
  static inline std::mutex mutex_;
  static inline int active_ = 0;
  static inline int saved_ = 0;
};

class SerialWorker {
 public:
  SerialWorker() : common_(ThreadCommon()), saved_(common_->nthreads_max) {
    common_->nthreads_max = 1;
    if (mkl_set_num_threads_local != nullptr) mkl_saved_ = mkl_set_num_threads_local(1);
  }
  ~SerialWorker() {
    common_->nthreads_max = saved_;
    if (mkl_set_num_threads_local != nullptr) mkl_set_num_threads_local(mkl_saved_);
  }
  SerialWorker(const SerialWorker&) = delete;
  SerialWorker& operator=(const SerialWorker&) = delete;

 private:
  cholmod_common* common_;
  int saved_;
  int mkl_saved_ = 0;
};

struct BatchState {
  explicit BatchState(int64_t total, std::function<void(int64_t)> work)
      : total(total), work(std::move(work)) {}

  void Drain() {
    SerialWorker serial;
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
  SerialBlas serial;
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

ffi::Error CheckFactor(const ffi::AnyBuffer& lx, const Symbolic& sym) {
  if (auto err = CheckFloat(lx, "factor"); err.failure()) return err;
  if (lx.dimensions().size() == 0 || lx.dimensions().back() != sym.xsize) {
    return ffi::Error::InvalidArgument("factor must have shape (..., xsize)");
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
    ReadDoubles a(values, b * sym.nnz, sym.nnz);
    WriteDoubles l(*lx, b * sym.xsize, sym.xsize);
    Factorize(sym, a.data(), l.data());
    l.Commit();
  });
  return ffi::Error::Success();
}

ffi::Error SolveImpl(ffi::ThreadPool pool, ffi::AnyBuffer lx, ffi::AnyBuffer rhs,
                     ffi::Result<ffi::AnyBuffer> x, int64_t id) {
  auto symbolic = Lookup(id);
  if (symbolic.has_error()) return symbolic.error();
  const Symbolic& sym = **symbolic;
  if (auto err = CheckFactor(lx, sym); err.failure()) return err;
  const auto dims = rhs.dimensions();
  if (dims.size() < 2 || dims[dims.size() - 2] != sym.n) {
    return ffi::Error::InvalidArgument("rhs must have shape (..., n, k)");
  }
  const int64_t n = sym.n;
  const int64_t k = dims.back();
  const int64_t batch = BatchSize(rhs, 2);
  ParallelFor(pool, batch, [&](int64_t b) {
    ReadDoubles l(lx, b * sym.xsize, sym.xsize);
    ReadDoubles rows(rhs, b * n * k, n * k);
    WriteDoubles out(*x, b * n * k, n * k);
    if (k == 1) {
      Solve(sym, l.data(), rows.data(), 1, out.data());
    } else {
      std::vector<double> cols(n * k);
      std::vector<double> sol(n * k);
      for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < k; ++j) cols[j * n + i] = rows.data()[i * k + j];
      }
      Solve(sym, l.data(), cols.data(), k, sol.data());
      for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < k; ++j) out.data()[i * k + j] = sol[j * n + i];
      }
    }
    out.Commit();
  });
  return ffi::Error::Success();
}

ffi::Error LogdetImpl(ffi::ThreadPool pool, ffi::AnyBuffer lx, ffi::Result<ffi::AnyBuffer> out,
                      int64_t id) {
  auto symbolic = Lookup(id);
  if (symbolic.has_error()) return symbolic.error();
  const Symbolic& sym = **symbolic;
  if (auto err = CheckFactor(lx, sym); err.failure()) return err;
  const int64_t batch = BatchSize(lx, 1);
  ParallelFor(pool, batch, [&](int64_t b) {
    ReadDoubles l(lx, b * sym.xsize, sym.xsize);
    WriteDoubles value(*out, b, 1);
    value.data()[0] = Logdet(sym, l.data());
    value.Commit();
  });
  return ffi::Error::Success();
}

ffi::Error SelinvImpl(ffi::ThreadPool pool, ffi::AnyBuffer lx, ffi::Result<ffi::AnyBuffer> sigma,
                      int64_t id) {
  auto symbolic = Lookup(id);
  if (symbolic.has_error()) return symbolic.error();
  const Symbolic& sym = **symbolic;
  if (auto err = CheckFactor(lx, sym); err.failure()) return err;
  const int64_t batch = BatchSize(lx, 1);
  ParallelFor(pool, batch, [&](int64_t b) {
    ReadDoubles l(lx, b * sym.xsize, sym.xsize);
    WriteDoubles entries(*sigma, b * sym.nnz, sym.nnz);
    auto work = Uninitialized(sym.xsize);
    SelectedInverse(sym, l.data(), work.get(), entries.data());
    entries.Commit();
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
