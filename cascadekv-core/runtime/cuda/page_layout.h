// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../block.h"
#include "ckv/profile.h"
#include <cuda_runtime_api.h>
#include <algorithm>

namespace cascadekv::device {
// A stored shard consists of complete [page][layer][K/V][token] rows.
// Split reads share one immutable source shard. Merge reads have already
// placed this rank's consecutive source shards in one private buffer.
inline int restore_pages(void* pool, TransferBlock& b, TransferRange range,
                         int page, int tp, int rank, int64_t capacity,
                         int device, cudaStream_t stream) {
  constexpr size_t planes = 96, tokens = 256, rows = planes * tokens;
  const int writer = b.writer_tp;
  if (!ckv::Profile::page_tp(writer) || !ckv::Profile::page_tp(tp) ||
      !pool || !b.host || !b.slots || b.tokens != tokens || b.skip < 0 ||
      b.skip > b.tokens || page < 16 || tokens % page || rank < 0 || rank >= tp)
    return cudaErrorInvalidValue;
  const size_t src_pitch = 2048 / writer, dst_pitch = 2048 / tp;
  const size_t width = std::min(src_pitch, dst_pitch);
  if (!range.bytes || range.offset >= rows * dst_pitch ||
      range.bytes > rows * dst_pitch - range.offset ||
      range.offset % width || range.bytes % width)
    return cudaErrorInvalidValue;
  for (int t = 0; t < b.tokens; t += page) {
    auto slot = b.slots[t];
    if (slot < 0 || slot % page || slot / page >= capacity)
      return cudaErrorInvalidValue;
    for (int i = 1; i < page; ++i)
      if (b.slots[t + i] != slot + i) return cudaErrorInvalidValue;
    for (int i = 0; i < t; i += page)
      if (b.slots[i] == slot && i + page > b.skip) return cudaErrorInvalidValue;
  }
  auto rc = cudaSetDevice(device);
  if (rc != cudaSuccess) return rc;
  b.copies = 0;
  const size_t page_rows = page * planes;
  const size_t src_x = (rank * dst_pitch) % src_pitch;
  auto src = static_cast<const char*>(b.host);
  auto dst = static_cast<char*>(pool);
  size_t end = (range.offset + range.bytes) / width;
  for (size_t i = range.offset / width; i < end;) {
    size_t row = i % rows;
    size_t first = row / page_rows * page;
    size_t in_page = row % page_rows;
    size_t height = std::min(end - i, page_rows - in_page);
    // A partial prefix skips the same tokens in every K/V plane.
    if (first < size_t(b.skip)) {
      if (first + page <= size_t(b.skip)) { i += height; continue; }
      size_t t = row % page;
      height = std::min(height, page - t);
      if (first + t < size_t(b.skip)) {
        i += std::min(height, size_t(b.skip) - first - t);
        continue;
      }
    }
    size_t out_row = size_t(b.slots[first]) * planes + in_page;
    rc = cudaMemcpy2DAsync(dst + out_row * dst_pitch + (i / rows) * width,
                           dst_pitch, src + i * src_pitch + src_x, src_pitch,
                           width, height, cudaMemcpyHostToDevice, stream);
    if (rc != cudaSuccess) return rc;
    ++b.copies;
    i += height;
  }
  return cudaSuccess;
}
}  // namespace cascadekv::device
