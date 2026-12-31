// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../page_layout.h"
#include <cuda_runtime_api.h>

namespace cascadekv::device {
inline int restore_pages(void* pool, TransferBlock& b, TransferRange range,
                         int page, int tp, int rank, int64_t capacity,
                         int layers, int pitch, int device,
                         cudaStream_t stream) {
  auto rc = cudaSetDevice(device);
  if (rc != cudaSuccess) return rc;
  return plan_pages(pool, b, range, page, tp, rank, capacity, layers, pitch,
                    [&](void* dst, size_t dp, const void* src, size_t sp,
                        size_t width, size_t height) {
                      return cudaMemcpy2DAsync(dst, dp, src, sp, width, height,
                                               cudaMemcpyHostToDevice, stream);
                    });
}
}  // namespace cascadekv::device
