// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api.h"

namespace dma {
using Stream = cascadekv::device::Stream;
using cascadekv::device::select;
constexpr int invalid = hipErrorInvalidValue;
constexpr int oom = hipErrorMemoryAllocation;
constexpr auto h2d = hipMemcpyHostToDevice;
constexpr auto d2h = hipMemcpyDeviceToHost;
inline int copy(void* dst, const void* src, size_t n, hipMemcpyKind kind,
                Stream stream) {
  return hipMemcpyAsync(dst, src, n, kind, stream);
}
inline int copy2d(void* dst, size_t dpitch, const void* src, size_t spitch,
                  size_t width, size_t height, hipMemcpyKind kind, Stream stream) {
  return hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, stream);
}
using Source = void*;
inline Source source(const void* p) { return const_cast<void*>(p); }
inline int issue(void** dst, Source* src, size_t* sizes, size_t count,
                 Stream stream) {
  // ROCm 7.2 requires a failure index and does not support attributes.
  // Earlier descriptors may already be queued on error. Never replay them.
  size_t failed = SIZE_MAX;
  return hipMemcpyBatchAsync(dst, src, sizes, count, nullptr, nullptr, 0,
                             &failed, stream);
}
}  // namespace dma
