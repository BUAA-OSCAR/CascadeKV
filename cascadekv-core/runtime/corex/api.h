// SPDX-License-Identifier: Apache-2.0
#pragma once
// These CUDA-compatible entry points come from the COREX SDK.
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace cascadekv::device {
using Stream = cudaStream_t;
using Event = cudaEvent_t;
constexpr int pending = cudaErrorNotReady;
constexpr bool can_wait_unrecorded = true;
inline int count(int* n) {
  return cudaGetDeviceCount(n);
}
inline int select(int id) {
  return cudaSetDevice(id);
}
inline int create_stream(Stream* s) {
  return cudaStreamCreateWithFlags(s, cudaStreamNonBlocking);
}
inline int create_high_priority_stream(Stream* s, int* actual) {
  int highest = 0;
  auto rc = cudaDeviceGetStreamPriorityRange(nullptr, &highest);
  if (rc != cudaSuccess) return rc;
  rc = cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, highest);
  if (rc != cudaSuccess) return rc;
  return cudaStreamGetPriority(*s, actual);
}
inline int destroy_stream(Stream s) {
  return cudaStreamDestroy(s);
}
inline int drain(Stream s) {
  return cudaStreamSynchronize(s);
}
inline int create_event(Event* e) {
  return cudaEventCreateWithFlags(e, cudaEventDisableTiming);
}
inline int destroy_event(Event e) {
  return cudaEventDestroy(e);
}
inline int record(Event e, Stream s) {
  return cudaEventRecord(e, s);
}
inline int wait(Event e) {
  return cudaEventSynchronize(e);
}
inline int query(Event e) {
  return cudaEventQuery(e);
}
inline int wait_on(Stream s, Event e) {
  return cudaStreamWaitEvent(s, e, 0);
}
inline int pin(void* ptr, size_t size) {
  return cudaHostRegister(ptr, size, 0);
}
inline int unpin(void* ptr) {
  return cudaHostUnregister(ptr);
}
inline int allocate(void** p, size_t bytes) {
  return cudaMalloc(p, bytes);
}
inline int release(void* p) {
  return cudaFree(p);
}
inline const char* error_string(int rc) {
  return cudaGetErrorString(static_cast<cudaError_t>(rc));
}
inline int allocate_host(void** p, size_t size) {
  return cudaMallocHost(p, size);
}
inline int release_host(void* p) {
  return cudaFreeHost(p);
}
inline int to_device(void* dst, const void* src, size_t n, Stream s) {
  return cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, s);
}
inline int reset() {
  return cudaDeviceReset();
}
inline int to_host(void* dst, const void* src, size_t n, Stream s) {
  return cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, s);
}

}  // namespace cascadekv::device
