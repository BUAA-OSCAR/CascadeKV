// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/shard.h"
#include <cuda_runtime_api.h>
#include <vector>

namespace cascadekv::device {
// Storage order remains [page, layer, K/V, token, head]. Only the device
// address changes: each layer owns two independent [slot, head] tensors.
// Snapshot gathers into the existing device ring. Restore writes directly
// to the destination planes, including byte ranges split across chunks.
template <bool snapshot>
int transfer_planes(const uint64_t* planes, int layers, int page, int width,
                    const int64_t* slots, void* packed, uint64_t offset,
                    uint64_t bytes, int skip, int writer, int reader, int rank,
                    cudaStream_t stream, uint64_t& copies) {
  struct Batch {
    std::vector<void*> dst;
    std::vector<const void*> src;
    std::vector<size_t> sizes;
  };
  thread_local Batch batch;
  batch.dst.clear();
  batch.src.clear();
  batch.sizes.clear();
  copies = 0;
  const uint64_t count = 2 * layers;
  const auto rows = count * ckv::KVLayout::tokens;
  const int rc = ckv::plan_shard(
      writer, reader, rank, rows, width, offset, bytes,
      [&](const ckv::ShardCopy& c) -> int {
        for (uint64_t i = 0; i < c.height;) {
          const auto row = c.row + i;
          const auto plane = row / page % count;
          const auto token = row / page / count * page + row % page;
          const auto n = std::min(c.height - i, page - row % page);
          if (token < uint64_t(skip)) {
            i += std::min(n, skip - token);
            continue;
          }
          auto* gpu = reinterpret_cast<char*>(planes[plane]) +
                      slots[token] * width + c.column;
          auto* data = static_cast<char*>(packed) + c.source + i * c.src_pitch;
          if (n == 1 || (c.width == c.src_pitch && c.width == c.dst_pitch)) {
            batch.dst.push_back(snapshot ? data : gpu);
            batch.src.push_back(snapshot ? gpu : data);
            batch.sizes.push_back(n * c.width);
          } else {
            // Different writer and reader TP widths require pitched copies.
            auto status =
                cudaMemcpy2DAsync(gpu, c.dst_pitch, data, c.src_pitch, c.width,
                                  n, cudaMemcpyHostToDevice, stream);
            if (status) return status;
            ++copies;
          }
          i += n;
        }
        return 0;
      });
  if (rc || batch.sizes.empty()) return rc;
  cudaMemcpyAttributes attr{};
  attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  size_t index = 0;
  copies += batch.sizes.size();
  return cudaMemcpyBatchAsync(batch.dst.data(), batch.src.data(),
                              batch.sizes.data(), batch.sizes.size(), &attr,
                              &index, 1, stream);
}
}  // namespace cascadekv::device
