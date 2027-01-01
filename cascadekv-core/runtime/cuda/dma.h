// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api.h"

namespace dma {
using Stream = cascadekv::device::Stream;
using cascadekv::device::select;
constexpr int invalid = cudaErrorInvalidValue;
constexpr int oom = cudaErrorMemoryAllocation;
constexpr auto h2d = cudaMemcpyHostToDevice;
constexpr auto d2h = cudaMemcpyDeviceToHost;
inline int copy(void* dst, const void* src, size_t n, cudaMemcpyKind kind,
                Stream stream) {
  return cudaMemcpyAsync(dst, src, n, kind, stream);
}
inline int copy2d(void* dst, size_t dpitch, const void* src, size_t spitch,
                  size_t width, size_t height, cudaMemcpyKind kind,
                  Stream stream) {
  return cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind,
                           stream);
}
using Source = const void*;
inline Source source(const void* p) {
  return p;
}
inline int issue(void** dst, Source* src, size_t* sizes, size_t count,
                 Stream stream) {
  cudaMemcpyAttributes attr{};
  attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  size_t first = 0;
  return cudaMemcpyBatchAsync(dst, src, sizes, count, &attr, &first, 1, stream);
}
}  // namespace dma
