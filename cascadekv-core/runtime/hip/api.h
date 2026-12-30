// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <hip/hip_runtime_api.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>

namespace cascadekv::device {
// A gfx target can cover several boards. Some ROCm builds omit the product name.
inline std::string model_name(int id) {
  hipDeviceProp_t prop{};
  if (hipGetDeviceProperties(&prop, id) != hipSuccess) return {};
  if (std::string(prop.name).find("MI210") != std::string::npos) return prop.name;
  char path[128];
  std::snprintf(path, sizeof(path),
                "/sys/bus/pci/devices/%04x:%02x:%02x.0/product_name",
                prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
  std::string board;
  std::ifstream file(path);
  if (std::getline(file, board) && !board.empty() && board != "Unknown")
    return board;
  return prop.name;
}
using Stream = hipStream_t;
using Event = hipEvent_t;
constexpr int pending = hipErrorNotReady;
constexpr bool can_wait_unrecorded = true;
inline int count(int* n) {
  return hipGetDeviceCount(n);
}
inline int select(int id) {
  return hipSetDevice(id);
}
inline int create_stream(Stream* s) {
  return hipStreamCreateWithFlags(s, hipStreamNonBlocking);
}
inline int create_high_priority_stream(Stream* s, int* actual) {
  int lowest = 0, highest = 0;
  auto rc = hipDeviceGetStreamPriorityRange(&lowest, &highest);
  if (rc != hipSuccess) return rc;
  rc = hipStreamCreateWithPriority(s, hipStreamNonBlocking, highest);
  if (rc != hipSuccess) return rc;
  return hipStreamGetPriority(*s, actual);
}
inline int destroy_stream(Stream s) {
  return hipStreamDestroy(s);
}
inline int drain(Stream s) {
  return hipStreamSynchronize(s);
}
inline int create_event(Event* e) {
  return hipEventCreateWithFlags(e, hipEventDisableTiming);
}
inline int destroy_event(Event e) {
  return hipEventDestroy(e);
}
inline int record(Event e, Stream s) {
  return hipEventRecord(e, s);
}
inline int wait(Event e) {
  return hipEventSynchronize(e);
}
inline int query(Event e) {
  return hipEventQuery(e);
}
inline int wait_on(Stream s, Event e) {
  return hipStreamWaitEvent(s, e, 0);
}
inline int pin(void* ptr, size_t size) {
  return hipHostRegister(ptr, size, 0);
}
inline int unpin(void* ptr) {
  return hipHostUnregister(ptr);
}
inline int allocate(void** p, size_t bytes) {
  return hipMalloc(p, bytes);
}
inline int release(void* p) {
  return hipFree(p);
}
inline const char* error_string(int rc) {
  return hipGetErrorString(static_cast<hipError_t>(rc));
}
inline int allocate_host(void** p, size_t size) {
  return hipHostMalloc(p, size);
}
inline int release_host(void* p) {
  return hipHostFree(p);
}
inline int to_device(void* dst, const void* src, size_t n, Stream s) {
  return hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, s);
}
inline int reset() {
  return hipDeviceReset();
}
inline int to_host(void* dst, const void* src, size_t n, Stream s) {
  return hipMemcpyAsync(dst, src, n, hipMemcpyDeviceToHost, s);
}

}  // namespace cascadekv::device
