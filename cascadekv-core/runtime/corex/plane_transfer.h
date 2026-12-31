// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "planes.h"
#include "plane_dma.h"
#include "block.h"
#include <algorithm>

namespace cascadekv::device {
// Auto reaches the size check only if batch DMA is unavailable.
// The DMA fallback is preferable for one or two large contiguous spans.
enum class PlaneRestore { Auto, Dma, Staged, Batch };

inline PlaneRestore choose_restore(PlaneRestore policy, uint64_t tile,
                                   uint64_t bytes) {
  if (policy != PlaneRestore::Auto) return policy;
  if (tile > 128 * 1024 || bytes / tile < 8) return PlaneRestore::Dma;
  return PlaneRestore::Staged;
}

inline int restore_planes(const uint64_t* planes, int layers, int page, int width,
                          TransferBlock& block, TransferRange range, int reader,
                          int rank, cudaStream_t stream, PlaneRestore policy,
                          void* scratch, uint64_t capacity) {
  const int writer = block.writer_tp ? block.writer_tp : reader;
  const uint64_t tile = uint64_t(page) * width;
  const uint64_t total = uint64_t(256) * 2 * layers * width;
  if (writer != reader || block.tokens != 256 || block.skip < 0 ||
      block.skip > 256 || block.skip % page || range.offset >= total ||
      !range.bytes || range.bytes > total - range.offset)
    return cudaErrorInvalidValue;
  // Only complete pages can be skipped in the head-major layout. Trim
  // the packed prefix before dispatch so that scratch never copies it.
  const auto first = std::max(range.offset, uint64_t(block.skip) * 2 * layers * width);
  const auto end = range.offset + range.bytes;
  block.copies = 0;
  if (first >= end) return cudaSuccess;
  const auto size = end - first;
  auto mode = choose_restore(policy, tile, size);
  if (mode == PlaneRestore::Dma || mode == PlaneRestore::Batch ||
      layers > kMaxPlaneLayers ||
      ((first | size) & 15)) {
    return transfer_planes<false>(planes, layers, page, width, block.slots,
        const_cast<void*>(block.host), first, size, 0, writer, reader, rank,
        stream, block.copies, mode == PlaneRestore::Batch);
  }
  auto* host = static_cast<const char*>(block.host) + first;
  // Each stream owns a scratch span. Its next H2D follows the kernel
  // on this stream even when several jobs share a completion event.
  if (!scratch || size > capacity) return cudaErrorInvalidValue;
  auto rc = cudaMemcpyAsync(scratch, host, size, cudaMemcpyHostToDevice, stream);
  if (rc != cudaSuccess) return rc;
  block.copies = 1;
  return corex_planes(false, planes, layers, page, width, block.slots,
                      scratch, first, size, 0, stream);
}
}  // namespace cascadekv::device
