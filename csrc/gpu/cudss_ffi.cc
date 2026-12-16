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

struct Slot {
  Device* device = nullptr;
  cudssConfig_t config = nullptr;
  std::vector<cudssData_t> data;
  bool analyzed = false;
  bool factored = false;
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

std::mutex& GroupsMutex() {
  static std::mutex mutex;
  return mutex;
}

std::unordered_map<int64_t, std::weak_ptr<SlotGroup>>& Groups() {
  static auto* groups = new std::unordered_map<int64_t, std::weak_ptr<SlotGroup>>();
  return *groups;
}

std::shared_ptr<SlotGroup> AcquireGroup(int64_t id) {
  std::lock_guard<std::mutex> lock(GroupsMutex());
  auto& weak = Groups()[id];
  auto group = weak.lock();
  if (!group) {
    group = std::make_shared<SlotGroup>();
    weak = group;
  }
  return group;
}

std::shared_ptr<SlotGroup> FindGroup(int64_t id) {
  std::lock_guard<std::mutex> lock(GroupsMutex());
  auto it = Groups().find(id);
  return it == Groups().end() ? nullptr : it->second.lock();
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

ffi::Error CreateCsr(MatrixGuard& out, int64_t n, int64_t nnz, void* indptr, void* indices,
                     void* values, ffi::DataType dtype, int64_t matrix_type) {
  SJ_CUDSS(cudssMatrixCreateCsr(&out.matrix, n, n, nnz, indptr, nullptr, indices, values,
                                CUDA_R_32I, CUDA_R_32I, ValueType(dtype),
                                CudssMatrixType(matrix_type), CudssView(matrix_type),
                                CUDSS_BASE_ZERO));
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

ffi::ErrorOr<std::unique_ptr<SlotState>> InstantiateImpl(ffi::Dictionary attrs) {
  auto slot = attrs.get<int64_t>("slot");
  if (slot.has_error()) return ffi::Unexpected(slot.error());
  auto state = std::make_unique<SlotState>();
  state->group = AcquireGroup(*slot);
  return state;
}

ffi::Error FactorImpl(cudaStream_t stream, int32_t ordinal, SlotState* state,
                      ffi::ScratchAllocator scratch, ffi::Buffer<ffi::S32> indptr,
                      ffi::Buffer<ffi::S32> indices, ffi::AnyBuffer values,
                      ffi::Result<ffi::Buffer<ffi::S32>> token, int64_t slot_id,
                      int64_t matrix_type, int64_t reordering_alg, int64_t factorization_alg,
                      int64_t solve_alg, int64_t ir_steps) {
  if (!IsFloating(values.element_type())) {
    return ffi::Error::InvalidArgument("values must be float32 or float64");
  }
  const int64_t n = indptr.dimensions().back() - 1;
  const int64_t nnz = indices.dimensions().back();
  const int64_t batch = BatchSize(values, 1);
  if (values.dimensions().back() != nnz) {
    return ffi::Error::InvalidArgument("values must have shape (..., nnz)");
  }
  Device& device = GetDevice(ordinal);
  Slot* slot = state->group->Get(ordinal);
  std::lock_guard<std::mutex> lock(device.mutex);
  slot->device = &device;
  if (auto err = PrepareHandle(device, stream); err.failure()) return err;
  if (slot->config != nullptr &&
      (slot->n != n || slot->nnz != nnz || slot->batch != batch ||
       slot->dtype != values.element_type() || slot->matrix_type != matrix_type)) {
    slot->Reset();
  }
  if (slot->config == nullptr) {
    SJ_CUDSS(cudssConfigCreate(&slot->config));
    if (auto err = SetConfig(slot->config, CUDSS_CONFIG_REORDERING_ALG, reordering_alg);
        err.failure())
      return err;
    if (auto err = SetConfig(slot->config, CUDSS_CONFIG_FACTORIZATION_ALG, factorization_alg);
        err.failure())
      return err;
    if (auto err = SetConfig(slot->config, CUDSS_CONFIG_SOLVE_ALG, solve_alg); err.failure())
      return err;
    if (auto err = SetConfig(slot->config, CUDSS_CONFIG_IR_N_STEPS, ir_steps); err.failure())
      return err;
    slot->data.assign(batch, nullptr);
    for (int64_t b = 0; b < batch; ++b) SJ_CUDSS(cudssDataCreate(device.handle, &slot->data[b]));
    slot->n = n;
    slot->nnz = nnz;
    slot->batch = batch;
    slot->dtype = values.element_type();
    slot->matrix_type = matrix_type;
  }
  const size_t width = ffi::ByteWidth(values.element_type());
  auto workspace = scratch.Allocate(2 * width * n);
  if (!workspace.has_value()) return ffi::Error::Internal("failed to allocate cuDSS workspace");
  char* base = static_cast<char*>(*workspace);
  MatrixGuard x;
  MatrixGuard rhs;
  if (auto err = CreateDense(x, n, 1, base, values.element_type()); err.failure()) return err;
  if (auto err = CreateDense(rhs, n, 1, base + width * n, values.element_type()); err.failure())
    return err;
  for (int64_t b = 0; b < batch; ++b) {
    MatrixGuard a;
    char* vp = static_cast<char*>(values.untyped_data()) + b * width * nnz;
    if (auto err = CreateCsr(a, n, nnz, indptr.typed_data(), indices.typed_data(), vp,
                             values.element_type(), matrix_type);
        err.failure())
      return err;
    if (!slot->analyzed) {
      SJ_CUDSS(cudssExecute(device.handle, CUDSS_PHASE_ANALYSIS, slot->config, slot->data[b],
                            a.matrix, x.matrix, rhs.matrix));
    }
    SJ_CUDSS(cudssExecute(device.handle, CUDSS_PHASE_FACTORIZATION, slot->config, slot->data[b],
                          a.matrix, x.matrix, rhs.matrix));
  }
  slot->analyzed = true;
  slot->factored = true;
  SJ_CUDA(cudaMemsetAsync(token->typed_data(), 0, token->size_bytes(), stream));
  return ffi::Error::Success();
}

ffi::ErrorOr<Slot*> FindSlot(int64_t slot_id, int32_t ordinal, std::shared_ptr<SlotGroup>& keep) {
  keep = FindGroup(slot_id);
  Slot* slot = keep ? keep->Find(ordinal) : nullptr;
  if (slot == nullptr || !slot->factored) {
    return ffi::Unexpected(ffi::Error::Internal("cuDSS factorization not found"));
  }
  return slot;
}

ffi::Error SolveImpl(cudaStream_t stream, int32_t ordinal, ffi::Buffer<ffi::S32> indptr,
                     ffi::Buffer<ffi::S32> indices, ffi::AnyBuffer values,
                     ffi::Buffer<ffi::S32> token, ffi::AnyBuffer rhs,
                     ffi::Result<ffi::AnyBuffer> x, int64_t slot_id, int64_t matrix_type) {
  std::shared_ptr<SlotGroup> keep;
  auto found = FindSlot(slot_id, ordinal, keep);
  if (found.has_error()) return found.error();
  Slot* slot = *found;
  const auto dims = rhs.dimensions();
  const int64_t n = slot->n;
  if (dims.size() < 2 || dims[dims.size() - 2] != n || rhs.element_type() != slot->dtype) {
    return ffi::Error::InvalidArgument("rhs must have shape (..., n, k) and the factor dtype");
  }
  const int64_t k = dims.back();
  const int64_t batch = BatchSize(rhs, 2);
  if (batch != slot->batch && slot->batch != 1) {
    return ffi::Error::InvalidArgument("rhs batch does not match the factorization batch");
  }
  Device& device = *slot->device;
  std::lock_guard<std::mutex> lock(device.mutex);
  if (auto err = PrepareHandle(device, stream); err.failure()) return err;
  const int64_t width = ffi::ByteWidth(rhs.element_type());
  const int64_t stride = width * n * k;
  for (int64_t c = 0; c < batch; ++c) {
    const int64_t index = slot->batch == 1 ? 0 : c;
    MatrixGuard a;
    MatrixGuard xm;
    MatrixGuard bm;
    char* vp = static_cast<char*>(values.untyped_data()) + index * width * slot->nnz;
    if (auto err = CreateCsr(a, n, slot->nnz, indptr.typed_data(), indices.typed_data(), vp,
                             slot->dtype, matrix_type);
        err.failure())
      return err;
    char* xp = static_cast<char*>(x->untyped_data()) + c * stride;
    char* bp = static_cast<char*>(rhs.untyped_data()) + c * stride;
    if (auto err = CreateDense(xm, n, k, xp, slot->dtype); err.failure()) return err;
    if (auto err = CreateDense(bm, n, k, bp, slot->dtype); err.failure()) return err;
    SJ_CUDSS(cudssExecute(device.handle, CUDSS_PHASE_SOLVE, slot->config, slot->data[index],
                          a.matrix, xm.matrix, bm.matrix));
  }
  return ffi::Error::Success();
}

ffi::Error LogdetImpl(cudaStream_t stream, int32_t ordinal, ffi::ScratchAllocator scratch,
                      ffi::Buffer<ffi::S32> token, ffi::Result<ffi::AnyBuffer> out,
                      int64_t slot_id, int64_t matrix_type) {
  std::shared_ptr<SlotGroup> keep;
  auto found = FindSlot(slot_id, ordinal, keep);
  if (found.has_error()) return found.error();
  Slot* slot = *found;
  const int64_t batch = static_cast<int64_t>(out->element_count());
  if (batch != slot->batch && slot->batch != 1) {
    return ffi::Error::InvalidArgument("logdet batch does not match the factorization batch");
  }
  Device& device = *slot->device;
  std::lock_guard<std::mutex> lock(device.mutex);
  if (auto err = PrepareHandle(device, stream); err.failure()) return err;
  const size_t width = ffi::ByteWidth(slot->dtype);
  const size_t bytes = width * slot->n * slot->batch;
  auto diag = scratch.Allocate(bytes);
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

XLA_FFI_DEFINE_HANDLER_SYMBOL(CudssFactorInstantiate, InstantiateImpl,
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
                                  .Attr<int64_t>("slot")
                                  .Attr<int64_t>("matrix_type")
                                  .Attr<int64_t>("reordering_alg")
                                  .Attr<int64_t>("factorization_alg")
                                  .Attr<int64_t>("solve_alg")
                                  .Attr<int64_t>("ir_steps"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(CudssSolve, SolveImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Attr<int64_t>("slot")
                                  .Attr<int64_t>("matrix_type"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(CudssLogdet, LogdetImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Ctx<ffi::ScratchAllocator>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Attr<int64_t>("slot")
                                  .Attr<int64_t>("matrix_type"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(CudssSelinv, SelinvImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .Attr<int64_t>("symbolic"));

}  // namespace sparsejax
