// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../page_layout.h"
#include "dma.h"

namespace cascadekv::device {
inline int restore_pages(void* pool, TransferBlock& b, TransferRange range,
                         int page, int tp, int rank, int64_t capacity,
                         int layers, int pitch, int device,
                         dma::Stream stream) {
  auto rc = dma::select(device);
  if (rc) return rc;
  return plan_pages(pool, b, range, page, tp, rank, capacity, layers, pitch,
                    [&](void* dst, size_t dp, const void* src, size_t sp,
                        size_t width, size_t height) {
                      return dma::copy2d(dst, dp, src, sp, width, height,
                                         dma::h2d, stream);
                    });
}
}  // namespace cascadekv::device
