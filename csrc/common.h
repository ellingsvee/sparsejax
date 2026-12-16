#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "xla/ffi/api/ffi.h"

namespace sparsejax {

namespace ffi = xla::ffi;

template <typename T>
class Registry {
 public:
  int64_t Add(std::shared_ptr<T> value) {
    std::lock_guard<std::mutex> lock(mutex_);
    const int64_t id = next_++;
    items_.emplace(id, std::move(value));
    return id;
  }

  std::shared_ptr<T> Get(int64_t id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = items_.find(id);
    return it == items_.end() ? nullptr : it->second;
  }

  void Drop(int64_t id) {
    std::lock_guard<std::mutex> lock(mutex_);
    items_.erase(id);
  }

 private:
  mutable std::mutex mutex_;
  int64_t next_ = 1;
  std::unordered_map<int64_t, std::shared_ptr<T>> items_;
};

inline int64_t Product(ffi::Span<const int64_t> dims, size_t begin, size_t end) {
  int64_t out = 1;
  for (size_t i = begin; i < end; ++i) out *= dims[i];
  return out;
}

inline int64_t BatchSize(const ffi::AnyBuffer& buffer, size_t trailing) {
  const auto dims = buffer.dimensions();
  if (dims.size() < trailing) return -1;
  return Product(dims, 0, dims.size() - trailing);
}

inline bool IsFloating(ffi::DataType dtype) {
  return dtype == ffi::DataType::F32 || dtype == ffi::DataType::F64;
}

inline void ToDouble(const ffi::AnyBuffer& buffer, int64_t offset, int64_t count, double* out) {
  if (buffer.element_type() == ffi::DataType::F64) {
    const double* src = buffer.typed_data<double>() + offset;
    std::copy(src, src + count, out);
  } else {
    const float* src = buffer.typed_data<float>() + offset;
    for (int64_t i = 0; i < count; ++i) out[i] = static_cast<double>(src[i]);
  }
}

inline void FromDouble(const double* src, int64_t offset, int64_t count, ffi::AnyBuffer& buffer) {
  if (buffer.element_type() == ffi::DataType::F64) {
    std::copy(src, src + count, buffer.typed_data<double>() + offset);
  } else {
    float* dst = buffer.typed_data<float>() + offset;
    for (int64_t i = 0; i < count; ++i) dst[i] = static_cast<float>(src[i]);
  }
}

}  // namespace sparsejax
