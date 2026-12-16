#pragma once

#include <algorithm>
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

inline std::unique_ptr<double[]> Uninitialized(int64_t count) {
  return std::unique_ptr<double[]>(new double[static_cast<size_t>(std::max<int64_t>(count, 1))]);
}

class ReadDoubles {
 public:
  ReadDoubles(ffi::DataType dtype, const void* base, int64_t offset, int64_t count) {
    if (dtype == ffi::DataType::F64) {
      data_ = static_cast<const double*>(base) + offset;
      return;
    }
    copy_ = Uninitialized(count);
    const float* src = static_cast<const float*>(base) + offset;
    std::copy(src, src + count, copy_.get());
    data_ = copy_.get();
  }
  ReadDoubles(const ffi::AnyBuffer& buffer, int64_t offset, int64_t count)
      : ReadDoubles(buffer.element_type(), buffer.untyped_data(), offset, count) {}
  const double* data() const { return data_; }

 private:
  std::unique_ptr<double[]> copy_;
  const double* data_ = nullptr;
};

class WriteDoubles {
 public:
  WriteDoubles(ffi::DataType dtype, void* base, int64_t offset, int64_t count)
      : count_(count) {
    if (dtype == ffi::DataType::F64) {
      data_ = static_cast<double*>(base) + offset;
      return;
    }
    target_ = static_cast<float*>(base) + offset;
    copy_ = Uninitialized(count);
    data_ = copy_.get();
  }
  WriteDoubles(ffi::AnyBuffer& buffer, int64_t offset, int64_t count)
      : WriteDoubles(buffer.element_type(), buffer.untyped_data(), offset, count) {}
  double* data() { return data_; }
  void Commit() {
    if (target_ != nullptr) std::copy(data_, data_ + count_, target_);
  }

 private:
  int64_t count_;
  std::unique_ptr<double[]> copy_;
  float* target_ = nullptr;
  double* data_ = nullptr;
};

}  // namespace sparsejax
