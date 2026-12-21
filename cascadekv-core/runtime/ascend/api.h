// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <acl/acl_rt.h>
#include <cstddef>
#include <cstdint>

namespace cascadekv::device {
using Stream = aclrtStream;
using Event = aclrtEvent;
constexpr int pending = -1;
constexpr bool can_wait_unrecorded = false;
inline int select(int id) {
  return aclrtSetDevice(id);
}
inline int create_stream(Stream* s) {
  return aclrtCreateStream(s);
}
inline int destroy_stream(Stream s) {
  return aclrtDestroyStream(s);
}
inline int drain(Stream s) {
  return aclrtSynchronizeStream(s);
}
inline int create_event(Event* e) {
  return aclrtCreateEventExWithFlag(e, ACL_EVENT_SYNC);
}
inline int destroy_event(Event e) {
  return aclrtDestroyEvent(e);
}
inline int record(Event e, Stream s) {
  return aclrtRecordEvent(e, s);
}
inline int wait(Event e) {
  return aclrtSynchronizeEvent(e);
}
inline int query(Event e) {
  aclrtEventRecordedStatus status;
  int rc = aclrtQueryEventStatus(e, &status);
  if (rc) return rc;
  return status == ACL_EVENT_RECORDED_STATUS_COMPLETE ? 0 : pending;
}
inline int wait_on(Stream s, Event e) {
  return aclrtStreamWaitEvent(s, e);
}
inline int pin(void* ptr, size_t size) {
  return aclrtHostRegisterV2(ptr, size, ACL_HOST_REG_PINNED);
}
inline int unpin(void* ptr) {
  return aclrtHostUnregister(ptr);
}
inline int allocate(void** p, size_t bytes) {
  return aclrtMalloc(p, bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
}
inline int release(void* p) {
  return aclrtFree(p);
}
inline int to_host(void* dst, const void* src, size_t n, Stream s) {
  return aclrtMemcpyAsync(dst, n, src, n, ACL_MEMCPY_DEVICE_TO_HOST, s);
}

inline int create_timer(Event*) {
  return pending;
}
inline void measure(Event*, int64_t&, int64_t&) {}
}  // namespace cascadekv::device
