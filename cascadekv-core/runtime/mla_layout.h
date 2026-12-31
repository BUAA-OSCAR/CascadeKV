// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "block.h"
#include <algorithm>

namespace cascadekv::device {
// The caller validates the token map and byte range before planning.
template <class Emit>
void plan_mla(const TransferBlock& b, TransferRange range, int64_t width,
              Emit emit) {
  const uint64_t stride = b.tokens * width;
  const auto [begin, bytes] = range;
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
      emit(layer, b.slots[first] * width + intra, pos, stop - pos);
      pos = stop;
    }
  }
}
}  // namespace cascadekv::device
