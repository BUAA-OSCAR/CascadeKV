// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cuda/mla.h"

#include <algorithm>
#include <vector>

namespace {
// The caller has checked the token map for bounds and aliases. Each chunk
// owns a disjoint byte interval, even when two streams split a token.
int RestoreMlaDma(const uint64_t* pools, MlaBlock* blocks, int64_t count,
                  int64_t layers, int64_t width, int device, cudaStream_t stream,
                  cudaEvent_t* marks, const MlaRange* ranges) {
  if (layers > 64 || width > 65536 || width % 16) return cudaErrorInvalidValue;
  for (int64_t i = 0; i < count; ++i) {
    const auto [offset, bytes] = ranges[i];
    const auto total = uint64_t(blocks[i].tokens * layers * width);
    if (blocks[i].tokens > 256 || !bytes || offset >= total ||
        bytes > total - offset)
      return cudaErrorInvalidValue;
  }
  auto rc = cudaSetDevice(device);
  if (rc != cudaSuccess) return rc;
  struct Plan {
    std::vector<void*> dst;
    std::vector<const void*> src;
    std::vector<size_t> sizes;
  };
  thread_local Plan plan;
  for (int64_t i = 0; i < count; ++i) {
    auto& b = blocks[i];
    if (b.skip == b.tokens) continue;
    plan.dst.clear();
    plan.src.clear();
    plan.sizes.clear();
    const uint64_t stride = b.tokens * width;
    const auto [begin, bytes] = ranges[i];
    const uint64_t end = begin + bytes;
    for (uint64_t layer = begin / stride; layer <= (end - 1) / stride; ++layer) {
      const uint64_t base = layer * stride;
      // Clip to this layer, the requested byte range and the uncached suffix.
      uint64_t pos = std::max(begin, base + b.skip * width);
      const uint64_t limit = std::min(end, base + stride);
      while (pos < limit) {
        const int64_t first = (pos - base) / width;
        int64_t next = first + 1;
        while (base + next * width < limit &&
               b.slots[next] == b.slots[next - 1] + 1)
          ++next;
        const uint64_t stop = std::min(limit, base + next * width);
        const uint64_t intra = (pos - base) % width;
        auto* dst = reinterpret_cast<char*>(pools[layer]);
        plan.dst.push_back(dst + b.slots[first] * width + intra);
        plan.src.push_back(static_cast<const char*>(b.host) + pos);
        plan.sizes.push_back(stop - pos);
        pos = stop;
      }
    }
    if (plan.sizes.empty()) continue;
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t index = 0;
    if (marks) {
      rc = cudaEventRecord(marks[3 * i], stream);
      if (rc != cudaSuccess) return rc;
    }
    rc = cudaMemcpyBatchAsync(plan.dst.data(), plan.src.data(), plan.sizes.data(),
                              plan.sizes.size(), &attr, &index, 1, stream);
    if (rc != cudaSuccess) return rc;
    b.copies = plan.sizes.size();
    if (marks) {
      // Preserve the three-event diagnostics ABI without a scatter launch.
      rc = cudaEventRecord(marks[3 * i + 1], stream);
      if (rc != cudaSuccess) return rc;
      rc = cudaEventRecord(marks[3 * i + 2], stream);
      if (rc != cudaSuccess) return rc;
    }
  }
  return cudaSuccess;
}
}  // namespace
