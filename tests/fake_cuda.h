// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime_api.h>

#include <atomic>
#include <cstring>
#include <thread>
namespace fake_cuda {
inline std::atomic<bool> hold{false}, waiting{false};
inline thread_local int device = -1;
inline std::atomic<int> selections[4]{}, events[4]{};
}  // namespace fake_cuda
extern "C" cudaError_t cudaSetDevice(int id) {
  fake_cuda::device = id;
  if (id >= 0 && id < 4) ++fake_cuda::selections[id];
  return cudaSuccess;
}
extern "C" cudaError_t cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned) {
  const int id = fake_cuda::device;
  if (id >= 0 && id < 4) ++fake_cuda::events[id];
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
