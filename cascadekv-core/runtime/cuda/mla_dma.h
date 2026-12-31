// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cuda/mla.h"
#include "../mla_layout.h"

#include <algorithm>
#include <vector>

namespace {
// The caller has checked the token map for bounds and aliases. Each chunk
// owns a disjoint byte interval, even when a chunk boundary splits a token.
int RestoreMlaDma(const uint64_t* pools, MlaBlock* blocks, int64_t count,
                  int64_t layers, int64_t width, int device,
                  cudaStream_t stream, const MlaRange* ranges) {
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
    cascadekv::device::plan_mla(
        b, ranges[i], width,
        [&](uint64_t layer, uint64_t dst, uint64_t src, size_t n) {
          plan.dst.push_back(reinterpret_cast<char*>(pools[layer]) + dst);
          plan.src.push_back(static_cast<const char*>(b.host) + src);
          plan.sizes.push_back(n);
        });
    if (plan.sizes.empty()) continue;
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t index = 0;
    rc = cudaMemcpyBatchAsync(plan.dst.data(), plan.src.data(),
                              plan.sizes.data(), plan.sizes.size(), &attr,
                              &index, 1, stream);
    if (rc != cudaSuccess) return rc;
    b.copies = plan.sizes.size();
  }
  return cudaSuccess;
}
}  // namespace
