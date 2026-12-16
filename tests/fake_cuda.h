// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime_api.h>

#include <atomic>
#include <cstring>
#include <thread>
namespace fake_cuda {
inline std::atomic<bool> hold{false}, waiting{false};
}  // namespace fake_cuda
extern "C" cudaError_t cudaSetDevice(int) {
  return cudaSuccess;
}
extern "C" cudaError_t cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned) {
  *ev = reinterpret_cast<cudaEvent_t>(ev);
  return cudaSuccess;
}
extern "C" cudaError_t cudaEventDestroy(cudaEvent_t) {
  return cudaSuccess;
}
extern "C" cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) {
  return cudaSuccess;
}
extern "C" cudaError_t cudaEventSynchronize(cudaEvent_t) {
  if (fake_cuda::hold) {
    fake_cuda::waiting = true;
    while (fake_cuda::hold) std::this_thread::yield();
  }
  return cudaSuccess;
}
extern "C" cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n,
                                       cudaMemcpyKind kind, cudaStream_t) {
  if (kind != cudaMemcpyHostToDevice && kind != cudaMemcpyDeviceToHost)
    return cudaErrorInvalidValue;
  std::memcpy(dst, src, n);
  return cudaSuccess;
}
