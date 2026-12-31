// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/shard.h"
#include <cuda_runtime_api.h>
#include <vector>

namespace cascadekv::device {
// COREX stores [page, layer, K/V, head, token, dim]. Each plane has its own base.
// Snapshot gathers into the existing device ring. Restore writes directly
// to the destination planes, including byte ranges split across chunks.
template <bool snapshot>
int transfer_planes(const uint64_t* planes, int layers, int page, int width,
                    const int64_t* slots, void* packed, uint64_t offset,
                    uint64_t bytes, int skip, int writer, int reader, int rank,
                    cudaStream_t stream, uint64_t& copies,
                    [[maybe_unused]] bool batch_supported = false) {
  // COREX FlashAttention pages are contiguous [head, token, dim].
  // A same-TP copy is a byte range within a page. Skipping a partial
  // page or repartitioning heads would require an HND-aware conversion.
  if (writer != reader || page <= 0 || skip % page) return cudaErrorInvalidValue;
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
          // Equal TP makes each complete row contiguous in both buffers.
          // plan_shard emits partial rows individually at chunk boundaries.
          batch.dst.push_back(snapshot ? data : gpu);
          batch.src.push_back(snapshot ? gpu : data);
          batch.sizes.push_back(n * c.width);
          i += n;
        }
        return 0;
      });
  if (rc || batch.sizes.empty()) return rc;
#ifdef CKV_COREX_BATCH_API
  if (batch_supported) {
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t index = 0;
    copies += batch.sizes.size();
    return cudaMemcpyBatchAsync(batch.dst.data(), batch.src.data(),
                                batch.sizes.data(), batch.sizes.size(), &attr,
                                &index, 1, stream);
  }
#endif
  for (size_t i = 0; i < batch.sizes.size(); ++i) {
    auto status = cudaMemcpyAsync(
        batch.dst[i], batch.src[i], batch.sizes[i],
        snapshot ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, stream);
    if (status != cudaSuccess) return status;
    ++copies;
  }
  return cudaSuccess;
}
}  // namespace cascadekv::device
