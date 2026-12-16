#include <cuda_runtime.h>

#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "common.h"
#include "cpu/symbolic.h"
#include "cudss.h"
#include "gpu/handlers.h"

extern "C" cudaError_t SparsejaxLogDiagSumF64(cudaStream_t stream, const double* diag,
                                              long long batch, long long n, long long stride,
                                              double scale, int positive, double* out);
extern "C" cudaError_t SparsejaxLogDiagSumF32(cudaStream_t stream, const float* diag,
                                              long long batch, long long n, long long stride,
                                              double scale, int positive, float* out);

namespace sparsejax {

namespace {

#define SJ_CUDSS(expr)                                                                       \
  do {                                                                                       \
    cudssStatus_t status_ = (expr);                                                          \
    if (status_ != CUDSS_STATUS_SUCCESS) {                                                   \
      return ffi::Error::Internal(std::string(#expr " failed with cuDSS status ") +          \
                                  std::to_string(static_cast<int>(status_)));                \
    }                                                                                        \
  } while (0)

#define SJ_CUDA(expr)                                                                        \
  do {                                                                                       \
    cudaError_t error_ = (expr);                                                             \
    if (error_ != cudaSuccess) {                                                             \
      return ffi::Error::Internal(std::string(#expr " failed: ") + cudaGetErrorString(error_)); \
    }                                                                                        \
  } while (0)

enum MatrixType : int64_t { kGeneral = 0, kSpd = 1, kSymmetric = 2 };

struct Device {
  std::mutex mutex;
  cudssHandle_t handle = nullptr;
};

Device& GetDevice(int ordinal) {
  static std::mutex mutex;
  static auto* devices = new std::unordered_map<int, std::unique_ptr<Device>>();
  std::lock_guard<std::mutex> lock(mutex);
  auto& device = (*devices)[ordinal];
  if (!device) device = std::make_unique<Device>();
  return *device;
}

struct Options {
  int64_t matrix_type;
  int64_t reordering_alg;
  int64_t factorization_alg;
  int64_t solve_alg;
  int64_t ir_steps;
};

struct Slot {
  Device* device = nullptr;
  cudssConfig_t config = nullptr;
  std::vector<cudssData_t> data;
  bool analyzed = false;
  bool factored = false;
  int32_t generation = 0;
  int64_t n = 0;
  int64_t nnz = 0;
  int64_t batch = 0;
  int64_t matrix_type = 0;
  ffi::DataType dtype = ffi::DataType::INVALID;

  void Reset() {
    for (cudssData_t d : data) cudssDataDestroy(device->handle, d);
    if (config != nullptr) cudssConfigDestroy(config);
    data.clear();
    config = nullptr;
    analyzed = false;
    factored = false;
  }

  ~Slot() {
    if (device == nullptr) return;
    std::lock_guard<std::mutex> lock(device->mutex);
    Reset();
  }
};

struct SlotGroup {
  int32_t id = 0;
  std::mutex mutex;
  std::unordered_map<int, std::unique_ptr<Slot>> slots;

  Slot* Get(int ordinal) {
    std::lock_guard<std::mutex> lock(mutex);
    auto& slot = slots[ordinal];
    if (!slot) slot = std::make_unique<Slot>();
    return slot.get();
  }

  Slot* Find(int ordinal) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = slots.find(ordinal);
    return it == slots.end() ? nullptr : it->second.get();
  }
};

struct Groups {
  std::mutex mutex;
  int32_t next = 1;
  std::unordered_map<int32_t, std::weak_ptr<SlotGroup>> items;
};

Groups& AllGroups() {
  static auto* groups = new Groups();
  return *groups;
}

std::shared_ptr<SlotGroup> NewGroup() {
  Groups& groups = AllGroups();
  std::lock_guard<std::mutex> lock(groups.mutex);
  for (auto it = groups.items.begin(); it != groups.items.end();) {
    it = it->second.expired() ? groups.items.erase(it) : std::next(it);
  }
  auto group = std::make_shared<SlotGroup>();
  group->id = groups.next++;
  groups.items[group->id] = group;
  return group;
}

std::shared_ptr<SlotGroup> FindGroup(int32_t id) {
  Groups& groups = AllGroups();
  std::lock_guard<std::mutex> lock(groups.mutex);
  auto it = groups.items.find(id);
  return it == groups.items.end() ? nullptr : it->second.lock();
}

struct SlotState {
  static ffi::TypeId id;
  std::shared_ptr<SlotGroup> group;
};

ffi::TypeId SlotState::id = {};
const XLA_FFI_TypeInfo kSlotStateInfo = ffi::MakeTypeInfo<SlotState>();

cudaDataType_t ValueType(ffi::DataType dtype) {
  return dtype == ffi::DataType::F64 ? CUDA_R_64F : CUDA_R_32F;
}

cudssMatrixType_t CudssMatrixType(int64_t matrix_type) {
  switch (matrix_type) {
    case kSpd:
      return CUDSS_MTYPE_SPD;
    case kSymmetric:
      return CUDSS_MTYPE_SYMMETRIC;
    default:
      return CUDSS_MTYPE_GENERAL;
  }
}

cudssMatrixViewType_t CudssView(int64_t matrix_type) {
  return matrix_type == kGeneral ? CUDSS_MVIEW_FULL : CUDSS_MVIEW_UPPER;
}

struct MatrixGuard {
  cudssMatrix_t matrix = nullptr;
  ~MatrixGuard() {
    if (matrix != nullptr) cudssMatrixDestroy(matrix);
  }
};

struct System {
  int64_t n;
  int64_t nnz;
  int64_t batch;
  ffi::DataType dtype;
  void* indptr;
  void* indices;
  char* values;

  char* Values(int64_t b) const { return values + b * ffi::ByteWidth(dtype) * nnz; }
};

ffi::ErrorOr<System> MakeSystem(ffi::Buffer<ffi::S32>& indptr, ffi::Buffer<ffi::S32>& indices,
                                ffi::AnyBuffer& values) {
  if (!IsFloating(values.element_type())) {
    return ffi::Unexpected(ffi::Error::InvalidArgument("values must be float32 or float64"));
  }
  System system;
  system.n = indptr.dimensions().back() - 1;
  system.nnz = indices.dimensions().back();
  system.batch = BatchSize(values, 1);
  system.dtype = values.element_type();
  system.indptr = indptr.typed_data();
  system.indices = indices.typed_data();
  system.values = static_cast<char*>(values.untyped_data());
  if (values.dimensions().back() != system.nnz) {
    return ffi::Unexpected(ffi::Error::InvalidArgument("values must have shape (..., nnz)"));
  }
  return system;
}

ffi::Error CreateCsr(MatrixGuard& out, const System& system, int64_t b, int64_t matrix_type) {
  SJ_CUDSS(cudssMatrixCreateCsr(&out.matrix, system.n, system.n, system.nnz, system.indptr,
                                nullptr, system.indices, system.Values(b), CUDA_R_32I, CUDA_R_32I,
                                ValueType(system.dtype), CudssMatrixType(matrix_type),
                                CudssView(matrix_type), CUDSS_BASE_ZERO));
  return ffi::Error::Success();
}

ffi::Error CreateDense(MatrixGuard& out, int64_t n, int64_t k, void* values, ffi::DataType dtype) {
  SJ_CUDSS(cudssMatrixCreateDn(&out.matrix, n, k, n, values, ValueType(dtype),
                               CUDSS_LAYOUT_COL_MAJOR));
  return ffi::Error::Success();
}

ffi::Error SetConfig(cudssConfig_t config, cudssConfigParam_t param, int64_t value) {
  if (value < 0) return ffi::Error::Success();
  int v = static_cast<int>(value);
  SJ_CUDSS(cudssConfigSet(config, param, &v, sizeof(v)));
  return ffi::Error::Success();
}

ffi::Error PrepareHandle(Device& device, cudaStream_t stream) {
  if (device.handle == nullptr) SJ_CUDSS(cudssCreate(&device.handle));
  SJ_CUDSS(cudssSetStream(device.handle, stream));
  return ffi::Error::Success();
}

ffi::Error Factorize(Device& device, Slot* slot, ffi::ScratchAllocator& scratch,
                     const System& system, const Options& options) {
  slot->device = &device;
  if (slot->config != nullptr &&
      (slot->n != system.n || slot->nnz != system.nnz || slot->batch != system.batch ||
       slot->dtype != system.dtype || slot->matrix_type != options.matrix_type)) {
    slot->Reset();
  }
  if (slot->config == nullptr) {
    SJ_CUDSS(cudssConfigCreate(&slot->config));
    if (auto err = SetConfig(slot->config, CUDSS_CONFIG_REORDERING_ALG, options.reordering_alg);
        err.failure())
      return err;
    if (auto err =
            SetConfig(slot->config, CUDSS_CONFIG_FACTORIZATION_ALG, options.factorization_alg);
        err.failure())
      return err;
    if (auto err = SetConfig(slot->config, CUDSS_CONFIG_SOLVE_ALG, options.solve_alg);
        err.failure())
      return err;
    if (auto err = SetConfig(slot->config, CUDSS_CONFIG_IR_N_STEPS, options.ir_steps);
        err.failure())
      return err;
    slot->data.assign(system.batch, nullptr);
    for (cudssData_t& d : slot->data) SJ_CUDSS(cudssDataCreate(device.handle, &d));
    slot->n = system.n;
    slot->nnz = system.nnz;
    slot->batch = system.batch;
    slot->dtype = system.dtype;
    slot->matrix_type = options.matrix_type;
  }
  const size_t width = ffi::ByteWidth(system.dtype);
  auto workspace = scratch.Allocate(2 * width * system.n);
  if (!workspace.has_value()) return ffi::Error::Internal("failed to allocate cuDSS workspace");
  char* base = static_cast<char*>(*workspace);
  MatrixGuard x;
  MatrixGuard rhs;
  if (auto err = CreateDense(x, system.n, 1, base, system.dtype); err.failure()) return err;
  if (auto err = CreateDense(rhs, system.n, 1, base + width * system.n, system.dtype);
      err.failure())
    return err;
  for (int64_t b = 0; b < system.batch; ++b) {
    MatrixGuard a;
    if (auto err = CreateCsr(a, system, b, options.matrix_type); err.failure()) return err;
    if (!slot->analyzed) {
      SJ_CUDSS(cudssExecute(device.handle, CUDSS_PHASE_ANALYSIS, slot->config, slot->data[b],
                            a.matrix, x.matrix, rhs.matrix));
    }
    SJ_CUDSS(cudssExecute(device.handle, CUDSS_PHASE_FACTORIZATION, slot->config, slot->data[b],
                          a.matrix, x.matrix, rhs.matrix));
  }
  slot->analyzed = true;
  slot->factored = true;
  slot->generation += 1;
  return ffi::Error::Success();
}

ffi::ErrorOr<Slot*> Resolve(cudaStream_t stream, int32_t ordinal, SlotState* own,
                            ffi::ScratchAllocator& scratch, Device& device, const System& system,
                            ffi::Buffer<ffi::S32>& token, const Options& options,
                            std::shared_ptr<SlotGroup>& keep) {
  int32_t stamp[2] = {0, 0};
  if (token.element_count() >= 2) {
    cudaError_t err = cudaMemcpyAsync(stamp, token.typed_data(), sizeof(stamp),
                                      cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
      return ffi::Unexpected(ffi::Error::Internal(cudaGetErrorString(err)));
    }
  }
  keep = FindGroup(stamp[0]);
  Slot* slot = keep ? keep->Find(ordinal) : nullptr;
  const bool valid = slot != nullptr && slot->factored && slot->generation == stamp[1] &&
                     slot->n == system.n && slot->nnz == system.nnz &&
                     slot->dtype == system.dtype && slot->matrix_type == options.matrix_type &&
                     (slot->batch == 1 || slot->batch == system.batch);
  if (valid) return slot;
  slot = own->group->Get(ordinal);
  if (auto err = Factorize(device, slot, scratch, system, options); err.failure()) {
    return ffi::Unexpected(err);
  }
  return slot;
}

ffi::ErrorOr<std::unique_ptr<SlotState>> InstantiateImpl(ffi::Dictionary) {
  auto state = std::make_unique<SlotState>();
  state->group = NewGroup();
  return state;
}

ffi::Error FactorImpl(cudaStream_t stream, int32_t ordinal, SlotState* state,
                      ffi::ScratchAllocator scratch, ffi::Buffer<ffi::S32> indptr,
                      ffi::Buffer<ffi::S32> indices, ffi::AnyBuffer values,
                      ffi::Result<ffi::Buffer<ffi::S32>> token, int64_t matrix_type,
                      int64_t reordering_alg, int64_t factorization_alg, int64_t solve_alg,
                      int64_t ir_steps) {
  auto system = MakeSystem(indptr, indices, values);
  if (system.has_error()) return system.error();
  const Options options{matrix_type, reordering_alg, factorization_alg, solve_alg, ir_steps};
  Device& device = GetDevice(ordinal);
  Slot* slot = state->group->Get(ordinal);
  std::lock_guard<std::mutex> lock(device.mutex);
  if (auto err = PrepareHandle(device, stream); err.failure()) return err;
  if (auto err = Factorize(device, slot, scratch, *system, options); err.failure()) return err;
  const int64_t rows = static_cast<int64_t>(token->element_count()) / 2;
  std::vector<int32_t> stamp(2 * rows);
  for (int64_t r = 0; r < rows; ++r) {
    stamp[2 * r] = state->group->id;
    stamp[2 * r + 1] = slot->generation;
  }
  SJ_CUDA(cudaMemcpyAsync(token->typed_data(), stamp.data(), stamp.size() * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));
  return ffi::Error::Success();
}

ffi::Error SolveImpl(cudaStream_t stream, int32_t ordinal, SlotState* state,
                     ffi::ScratchAllocator scratch, ffi::Buffer<ffi::S32> indptr,
                     ffi::Buffer<ffi::S32> indices, ffi::AnyBuffer values,
                     ffi::Buffer<ffi::S32> token, ffi::AnyBuffer rhs,
                     ffi::Result<ffi::AnyBuffer> x, int64_t matrix_type, int64_t reordering_alg,
                     int64_t factorization_alg, int64_t solve_alg, int64_t ir_steps) {
  auto system = MakeSystem(indptr, indices, values);
  if (system.has_error()) return system.error();
  const auto dims = rhs.dimensions();
  const int64_t n = system->n;
  if (dims.size() < 2 || dims[dims.size() - 2] != n || rhs.element_type() != system->dtype) {
    return ffi::Error::InvalidArgument("rhs must have shape (..., n, k) and the values dtype");
  }
  const int64_t k = dims.back();
  const int64_t batch = BatchSize(rhs, 2);
  if (system->batch != 1 && system->batch != batch) {
    return ffi::Error::InvalidArgument("rhs batch does not match the values batch");
  }
  const Options options{matrix_type, reordering_alg, factorization_alg, solve_alg, ir_steps};
  Device& device = GetDevice(ordinal);
  std::lock_guard<std::mutex> lock(device.mutex);
  if (auto err = PrepareHandle(device, stream); err.failure()) return err;
  std::shared_ptr<SlotGroup> keep;
  auto resolved = Resolve(stream, ordinal, state, scratch, device, *system, token, options, keep);
  if (resolved.has_error()) return resolved.error();
  Slot* slot = *resolved;
  const int64_t stride = ffi::ByteWidth(system->dtype) * n * k;
  for (int64_t c = 0; c < batch; ++c) {
    const int64_t index = slot->batch == 1 ? 0 : c;
    MatrixGuard a;
    MatrixGuard xm;
    MatrixGuard bm;
    if (auto err = CreateCsr(a, *system, system->batch == 1 ? 0 : c, matrix_type); err.failure())
      return err;
    char* xp = static_cast<char*>(x->untyped_data()) + c * stride;
    char* bp = static_cast<char*>(rhs.untyped_data()) + c * stride;
    if (auto err = CreateDense(xm, n, k, xp, system->dtype); err.failure()) return err;
    if (auto err = CreateDense(bm, n, k, bp, system->dtype); err.failure()) return err;
    SJ_CUDSS(cudssExecute(device.handle, CUDSS_PHASE_SOLVE, slot->config, slot->data[index],
                          a.matrix, xm.matrix, bm.matrix));
  }
  return ffi::Error::Success();
}

ffi::Error LogdetImpl(cudaStream_t stream, int32_t ordinal, SlotState* state,
                      ffi::ScratchAllocator scratch, ffi::Buffer<ffi::S32> indptr,
                      ffi::Buffer<ffi::S32> indices, ffi::AnyBuffer values,
                      ffi::Buffer<ffi::S32> token, ffi::Result<ffi::AnyBuffer> out,
                      int64_t matrix_type, int64_t reordering_alg, int64_t factorization_alg,
                      int64_t solve_alg, int64_t ir_steps) {
  auto system = MakeSystem(indptr, indices, values);
  if (system.has_error()) return system.error();
  const int64_t batch = static_cast<int64_t>(out->element_count());
  if (system->batch != 1 && system->batch != batch) {
    return ffi::Error::InvalidArgument("output batch does not match the values batch");
  }
  const Options options{matrix_type, reordering_alg, factorization_alg, solve_alg, ir_steps};
  Device& device = GetDevice(ordinal);
  std::lock_guard<std::mutex> lock(device.mutex);
  if (auto err = PrepareHandle(device, stream); err.failure()) return err;
  std::shared_ptr<SlotGroup> keep;
  auto resolved = Resolve(stream, ordinal, state, scratch, device, *system, token, options, keep);
  if (resolved.has_error()) return resolved.error();
  Slot* slot = *resolved;
  const size_t width = ffi::ByteWidth(slot->dtype);
  auto diag = scratch.Allocate(width * slot->n * slot->batch);
  if (!diag.has_value()) return ffi::Error::Internal("failed to allocate the factor diagonal");
  for (int64_t b = 0; b < slot->batch; ++b) {
    size_t written = 0;
    char* dp = static_cast<char*>(*diag) + b * width * slot->n;
    SJ_CUDSS(cudssDataGet(device.handle, slot->data[b], CUDSS_DATA_DIAG, dp, width * slot->n,
                          &written));
  }
  const long long stride = slot->batch == 1 ? 0 : slot->n;
  const int positive = matrix_type == kSpd ? 1 : 0;
  const double scale = matrix_type == kSpd ? 2.0 : 1.0;
  if (slot->dtype == ffi::DataType::F64) {
    SJ_CUDA(SparsejaxLogDiagSumF64(stream, static_cast<const double*>(*diag), batch, slot->n,
                                   stride, scale, positive, out->typed_data<double>()));
  } else {
    SJ_CUDA(SparsejaxLogDiagSumF32(stream, static_cast<const float*>(*diag), batch, slot->n,
                                   stride, scale, positive, out->typed_data<float>()));
  }
  return ffi::Error::Success();
}

ffi::Error SelinvImpl(cudaStream_t stream, ffi::AnyBuffer values, ffi::Result<ffi::AnyBuffer> sigma,
                      int64_t symbolic_id) {
  auto symbolic = Symbolics().Get(symbolic_id);
  if (!symbolic) return ffi::Error::InvalidArgument("unknown symbolic analysis id");
  const Symbolic& sym = *symbolic;
  if (!IsFloating(values.element_type()) || values.dimensions().back() != sym.nnz) {
    return ffi::Error::InvalidArgument("values must be floating with shape (..., nnz)");
  }
  const bool f64 = values.element_type() == ffi::DataType::F64;
  const int64_t batch = BatchSize(values, 1);
  const size_t bytes = values.size_bytes();
  std::vector<char> host(bytes);
  SJ_CUDA(cudaMemcpyAsync(host.data(), values.untyped_data(), bytes, cudaMemcpyDeviceToHost,
                          stream));
  SJ_CUDA(cudaStreamSynchronize(stream));
  std::vector<double> a(sym.nnz);
  std::vector<double> lx(sym.xsize);
  std::vector<double> entries(sym.nnz);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t p = 0; p < sym.nnz; ++p) {
      const int64_t q = b * sym.nnz + p;
      a[p] = f64 ? reinterpret_cast<const double*>(host.data())[q]
                 : static_cast<double>(reinterpret_cast<const float*>(host.data())[q]);
    }
    Factorize(sym, a.data(), lx.data());
    SelectedInverse(sym, lx.data(), entries.data());
    for (int64_t p = 0; p < sym.nnz; ++p) {
      const int64_t q = b * sym.nnz + p;
      if (f64) {
        reinterpret_cast<double*>(host.data())[q] = entries[p];
      } else {
        reinterpret_cast<float*>(host.data())[q] = static_cast<float>(entries[p]);
      }
    }
  }
  SJ_CUDA(cudaMemcpyAsync(sigma->untyped_data(), host.data(), bytes, cudaMemcpyHostToDevice,
                          stream));
  SJ_CUDA(cudaStreamSynchronize(stream));
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_TypeId* SlotStateTypeId() { return &SlotState::id; }
const XLA_FFI_TypeInfo* SlotStateTypeInfo() { return &kSlotStateInfo; }

XLA_FFI_DEFINE_HANDLER_SYMBOL(CudssInstantiate, InstantiateImpl,
                              ffi::Ffi::BindInstantiate().Attrs());

XLA_FFI_DEFINE_HANDLER_SYMBOL(CudssFactor, FactorImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Ctx<ffi::State<SlotState>>()
                                  .Ctx<ffi::ScratchAllocator>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::Buffer<ffi::S32>>()
                                  .Attr<int64_t>("matrix_type")
                                  .Attr<int64_t>("reordering_alg")
                                  .Attr<int64_t>("factorization_alg")
                                  .Attr<int64_t>("solve_alg")
                                  .Attr<int64_t>("ir_steps"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(CudssSolve, SolveImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Ctx<ffi::State<SlotState>>()
                                  .Ctx<ffi::ScratchAllocator>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Attr<int64_t>("matrix_type")
                                  .Attr<int64_t>("reordering_alg")
                                  .Attr<int64_t>("factorization_alg")
                                  .Attr<int64_t>("solve_alg")
                                  .Attr<int64_t>("ir_steps"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(CudssLogdet, LogdetImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Ctx<ffi::State<SlotState>>()
                                  .Ctx<ffi::ScratchAllocator>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Attr<int64_t>("matrix_type")
                                  .Attr<int64_t>("reordering_alg")
                                  .Attr<int64_t>("factorization_alg")
                                  .Attr<int64_t>("solve_alg")
                                  .Attr<int64_t>("ir_steps"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(CudssSelinv, SelinvImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Attr<int64_t>("symbolic"));

}  // namespace sparsejax
