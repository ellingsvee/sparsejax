#include <cuda_runtime.h>
#include <math.h>

namespace {

constexpr int kBlock = 256;

template <typename T>
__global__ void LogDiagSum(const T* diag, long long n, long long stride, double scale, int positive, T* out) {
  __shared__ double partial[kBlock];
  const T* d = diag + blockIdx.x * stride;
  double acc = 0.0;
  for (long long i = threadIdx.x; i < n; i += blockDim.x) {
    const double v = static_cast<double>(d[i]);
    acc += (positive && !(v > 0.0)) ? nan("") : log(fabs(v));
  }
  partial[threadIdx.x] = acc;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) partial[threadIdx.x] += partial[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) out[blockIdx.x] = static_cast<T>(scale * partial[0]);
}

}  // namespace

extern "C" cudaError_t SparsejaxLogDiagSumF64(cudaStream_t stream, const double* diag,
                                              long long batch, long long n, long long stride, double scale,
                                              int positive, double* out) {
  LogDiagSum<<<batch, kBlock, 0, stream>>>(diag, n, stride, scale, positive, out);
  return cudaGetLastError();
}

extern "C" cudaError_t SparsejaxLogDiagSumF32(cudaStream_t stream, const float* diag,
                                              long long batch, long long n, long long stride, double scale,
                                              int positive, float* out) {
  LogDiagSum<<<batch, kBlock, 0, stream>>>(diag, n, stride, scale, positive, out);
  return cudaGetLastError();
}
