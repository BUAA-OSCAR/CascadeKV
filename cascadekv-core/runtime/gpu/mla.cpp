// SPDX-License-Identifier: Apache-2.0
// Restore [1,L,T,H] CPU blocks into vLLM's independent [B,P,H] MLA layers.
#include "mla.h"
#include "../mla_layout.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

namespace {
// The caller has checked the token map for bounds and aliases. Each chunk
// owns a disjoint byte interval, even when a chunk boundary splits a token.
int RestoreMlaDma(const uint64_t* pools, MlaBlock* blocks, int64_t count,
                  int64_t layers, int64_t width, int device, dma::Stream stream,
                  const MlaRange* ranges) {
  if (layers > 64 || width > 65536 || width % 16) return dma::invalid;
  for (int64_t i = 0; i < count; ++i) {
    const auto [offset, bytes] = ranges[i];
    const auto total = uint64_t(blocks[i].tokens * layers * width);
    if (blocks[i].tokens > 256 || !bytes || offset >= total ||
        bytes > total - offset)
      return dma::invalid;
  }
  auto rc = dma::select(device);
  if (rc != 0) return rc;
  struct Plan {
    std::vector<void*> dst;
    std::vector<dma::Source> src;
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
          plan.src.push_back(
              dma::source(static_cast<const char*>(b.host) + src));
          plan.sizes.push_back(n);
        });
    if (plan.sizes.empty()) continue;
    rc = dma::issue(plan.dst.data(), plan.src.data(), plan.sizes.data(),
                    plan.sizes.size(), stream);
    if (rc != 0) return rc;
    b.copies = plan.sizes.size();
  }
  return 0;
}
}  // namespace

// A negative return value requests ordered single-block submission. No GPU
// work has been issued in that case. Positive values are GPU error codes.
int RestoreMla(const uint64_t* ptrs, MlaBlock* blocks, int64_t count,
               int64_t layers, int64_t width, int64_t capacity, int device,
               void* stream_ptr, void* scratch, int64_t scratch_bytes,
               const MlaRange* ranges, bool batch_dma) {
  constexpr auto limit = std::numeric_limits<int64_t>::max();
  if ((!scratch && !batch_dma) || !ranges || !ptrs || !blocks || !stream_ptr ||
      count <= 0 || layers <= 0 || width <= 0 || capacity <= 0 ||
      capacity > limit / width)
    return dma::invalid;
  try {
    thread_local std::vector<int64_t> slots;
    slots.clear();
    for (int64_t i = 0; i < layers; ++i)
      if (!ptrs[i]) return dma::invalid;
    for (int64_t i = 0; i < count; ++i) {
      auto& block = blocks[i];
      block.copies = 0;
      if (!block.host || !block.slots || block.tokens <= 0 || block.skip < 0 ||
          block.skip > block.tokens || block.tokens > limit / width / layers)
        return dma::invalid;
      // Chunks of one block share the same map. Only disjoint ranges
      // can reuse its alias check, even when completions arrive out of order.
      bool checked = false;
      for (int64_t j = 0; j < i; ++j) {
        if (blocks[j].slots != block.slots) continue;
        auto a = ranges[j], b = ranges[i];
        if (a.offset > b.offset) std::swap(a, b);
        if (blocks[j].tokens != block.tokens || blocks[j].skip != block.skip ||
            a.bytes > b.offset - a.offset)
          return -1;
        checked = true;
      }
      if (checked) continue;
      slots.insert(slots.end(), block.slots + block.skip,
                   block.slots + block.tokens);
    }
    if (slots.empty()) return 0;
    std::sort(slots.begin(), slots.end());
    if (slots.front() < 0 || slots.back() >= capacity) return dma::invalid;
    // Page aliases between requests must not enter an unordered GPU batch.
    if (std::adjacent_find(slots.begin(), slots.end()) != slots.end())
      return count == 1 ? dma::invalid : -1;
    if (batch_dma)
      return RestoreMlaDma(ptrs, blocks, count, layers, width, device,
                           static_cast<dma::Stream>(stream_ptr), ranges);
    return ScatterMla(ptrs, blocks, count, layers, width, device, stream_ptr,
                      scratch, scratch_bytes, ranges);
  } catch (const std::bad_alloc&) {
    return dma::oom;
  } catch (const std::length_error&) {
    return dma::invalid;
  }
}
