// SPDX-License-Identifier: Apache-2.0
// Host-only CUDA shim for testing real file I/O without an accelerator.
#pragma once
#include "fake_cuda.h"
#include <cstdlib>
extern "C" cudaError_t cudaEventQuery(cudaEvent_t) {
  return cudaSuccess;
}
namespace fake_cuda {
inline void (*on_wait)(cudaStream_t, cudaEvent_t) = nullptr;
}
extern "C" cudaError_t cudaStreamWaitEvent(cudaStream_t stream,
                                           cudaEvent_t event, unsigned) {
  if (fake_cuda::on_wait) fake_cuda::on_wait(stream, event);
  return cudaSuccess;
}
extern "C" cudaError_t cudaMalloc(void** out, size_t bytes) {
  *out = std::malloc(bytes);
  return *out ? cudaSuccess : cudaErrorMemoryAllocation;
}
extern "C" cudaError_t cudaFree(void* p) {
  std::free(p);
  return cudaSuccess;
}
int GatherSnapshot(const uint64_t* pools, bool mla, int layers, int width,
                   int page, const uint32_t* pages, void* output,
                   cudaStream_t) {
  if (mla) return cudaErrorInvalidValue;
  size_t stride = page * layers * 2 * width;
  for (int i = 0; i < 256 / page; i++)
    std::memcpy(static_cast<char*>(output) + i * stride,
                reinterpret_cast<const char*>(pools[0]) + pages[i] * stride,
                stride);
  return cudaSuccess;
}
namespace fake_cuda {
inline std::atomic<int> pins{0}, pin_limit{-1}, fail_unpin_at{-1};
}
extern "C" cudaError_t cudaHostRegister(void*, size_t, unsigned) {
  if (fake_cuda::pins == fake_cuda::pin_limit) return cudaErrorMemoryAllocation;
  ++fake_cuda::pins;
  return cudaSuccess;
}
extern "C" cudaError_t cudaHostUnregister(void*) {
  if (fake_cuda::pins == fake_cuda::fail_unpin_at) {
    fake_cuda::fail_unpin_at = -1;
    return cudaErrorInvalidValue;
  }
  --fake_cuda::pins;
  return cudaSuccess;
}
extern "C" cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) {
  *s = reinterpret_cast<cudaStream_t>(s);
  return cudaSuccess;
}
extern "C" cudaError_t cudaStreamDestroy(cudaStream_t) {
  return cudaSuccess;
}
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t) {
  return cudaSuccess;
}
namespace fake_cuda {
inline thread_local cudaError_t batch_error = cudaSuccess;
}
extern "C" cudaError_t cudaGetLastError() {
  auto rc = fake_cuda::batch_error;
  fake_cuda::batch_error = cudaSuccess;
  return rc;
}
extern "C" cudaError_t cudaMemcpyBatchAsync(void* const* dsts,
                                            const void* const* srcs,
                                            const size_t* sizes, size_t count,
                                            cudaMemcpyAttributes*, size_t*,
                                            size_t, cudaStream_t) {
  if (fake_cuda::batch_error != cudaSuccess) return fake_cuda::batch_error;
  for (size_t i = 0; i < count; ++i) std::memcpy(dsts[i], srcs[i], sizes[i]);
  return cudaSuccess;
}
