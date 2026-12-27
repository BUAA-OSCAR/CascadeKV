// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace cascadekv::device {
using Stream = cudaStream_t;
using Event = cudaEvent_t;
constexpr int pending = cudaErrorNotReady;
constexpr bool can_wait_unrecorded = true;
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
inline int to_host(void* dst, const void* src, size_t n, Stream s) {
  return cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, s);
}

inline int create_timer(Event* e) {
  return cudaEventCreate(e);
}
inline void measure(Event* events, int64_t& dma_ns, int64_t& scatter_ns) {
  float dma, scatter;
  if (!cudaEventElapsedTime(&dma, events[0], events[1]) &&
      !cudaEventElapsedTime(&scatter, events[1], events[2])) {
    dma_ns = int64_t(dma * 1e6f);
    scatter_ns = int64_t(scatter * 1e6f);
  }
}
}  // namespace cascadekv::device
