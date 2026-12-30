// SPDX-License-Identifier: Apache-2.0
// Restore [1,L,T,H] CPU blocks into vLLM's independent [B,P,H] MLA layers.
#include "mla.h"
#include "mla_dma.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

// A negative return value requests ordered single-block submission. No GPU
// work has been issued in that case. Positive values are GPU error codes.
int RestoreMla(const uint64_t* ptrs, MlaBlock* blocks, int64_t count,
               int64_t layers, int64_t width, int64_t capacity, int device,
               void* stream_ptr, void* scratch, int64_t scratch_bytes,
               const MlaRange* ranges, bool batch_dma) {
  constexpr auto limit = std::numeric_limits<int64_t>::max();
  if (!ranges || !ptrs || !blocks || !stream_ptr || count <= 0 ||
      layers <= 0 || width <= 0 || capacity <= 0 || capacity > limit / width)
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
    if (slots.front() < 0 || slots.back() >= capacity)
      return dma::invalid;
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
