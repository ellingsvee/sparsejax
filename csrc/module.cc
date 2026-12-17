#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <stdexcept>

#include "cpu/handlers.h"
#include "cpu/symbolic.h"

#ifdef SPARSEJAX_CUDA
#include "gpu/handlers.h"
#endif

namespace nb = nanobind;

namespace {

using IndexArray = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <typename T>
nb::capsule Capsule(T* fn) {
  return nb::capsule(reinterpret_cast<void*>(fn));
}

nb::dict CpuTargets() {
  nb::dict out;
  out["sj_chol_factor"] = Capsule(sparsejax::CholFactor);
  out["sj_chol_solve"] = Capsule(sparsejax::CholSolve);
  out["sj_chol_logdet"] = Capsule(sparsejax::CholLogdet);
  out["sj_chol_selinv"] = Capsule(sparsejax::CholSelinv);
  return out;
}

nb::dict GpuTargets() {
  nb::dict out;
#ifdef SPARSEJAX_CUDA
  auto staged = [](auto* execute) {
    nb::dict stages;
    stages["instantiate"] = Capsule(sparsejax::CudssInstantiate);
    stages["execute"] = Capsule(execute);
    return stages;
  };
  out["sj_cudss_factor"] = staged(sparsejax::CudssFactor);
  out["sj_cudss_solve"] = staged(sparsejax::CudssSolve);
  out["sj_cudss_logdet"] = staged(sparsejax::CudssLogdet);
  out["sj_cudss_selinv"] = Capsule(sparsejax::CudssSelinv);
#endif
  return out;
}

nb::dict GpuTypes() {
  nb::dict out;
#ifdef SPARSEJAX_CUDA
  nb::dict slot;
  slot["type_id"] = nb::capsule(reinterpret_cast<void*>(sparsejax::SlotStateTypeId()));
  slot["type_info"] = nb::capsule(
      const_cast<void*>(reinterpret_cast<const void*>(sparsejax::SlotStateTypeInfo())));
  out["sparsejax_cudss_slot"] = slot;
#endif
  return out;
}

nb::dict Analyze(IndexArray indptr, IndexArray indices, int64_t n, int ordering) {
  if (static_cast<int64_t>(indptr.shape(0)) != n + 1) {
    throw std::invalid_argument("indptr must have length n + 1");
  }
  std::shared_ptr<sparsejax::Symbolic> symbolic;
  int64_t id = 0;
  {
    nb::gil_scoped_release release;
    symbolic = sparsejax::Analyze(indptr.data(), indices.data(), n, ordering);
    id = sparsejax::Symbolics().Add(symbolic);
  }
  nb::dict out;
  out["id"] = id;
  out["xsize"] = symbolic->xsize;
  out["nsuper"] = symbolic->nsuper;
  out["ordering"] = symbolic->factor->ordering;
  int64_t nnz_l = 0;
  for (int64_t k = 0; k < symbolic->nsuper; ++k) {
    const int64_t ncols = symbolic->super[k + 1] - symbolic->super[k];
    const int64_t nrows = symbolic->pi[k + 1] - symbolic->pi[k];
    nnz_l += ncols * nrows - ncols * (ncols - 1) / 2;
  }
  out["nnz_l"] = nnz_l;
  return out;
}

}  // namespace

NB_MODULE(_native, m) {
  m.def("cpu_targets", &CpuTargets);
  m.def("gpu_targets", &GpuTargets);
  m.def("gpu_types", &GpuTypes);
  m.def("analyze", &Analyze, nb::arg("indptr"), nb::arg("indices"), nb::arg("n"),
        nb::arg("ordering"));
  m.def("release", [](int64_t id) { sparsejax::Symbolics().Drop(id); });
#ifdef SPARSEJAX_CUDA
  m.attr("has_cuda") = true;
#else
  m.attr("has_cuda") = false;
#endif
}
