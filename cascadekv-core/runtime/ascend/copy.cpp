// SPDX-License-Identifier: Apache-2.0
#include "ascend/copy.h"
#include <algorithm>
#include <cerrno>

namespace cascadekv::ascend {
Block Mapping::prepare(void* host, const int64_t* slots, int tokens, int skip) {
  int count = 0;
  for (int t = skip; t < tokens;) {
    int next = t + 1;
    while (next < tokens && slots[next] == slots[next - 1] + 1) ++next;
    runs[count++] = {slots[t], t, next};
    t = next;
  }
  return {host, runs, count, tokens, 0};
}

int copy(const Layout& layout, Block& block, uint64_t offset, uint64_t size,
         aclrtMemcpyKind kind, device::Stream stream) {
  // A layer contains two planes of potentially unequal width (MLA).
  const uint64_t layer = block.tokens * (layout.width[0] + layout.width[1]);
  const auto end = offset + size;
  const auto first = offset / layer;
  uint64_t plane = first * layer;
  for (size_t i = 2 * first; i < layout.pools.size() && plane < end; ++i) {
    const auto width = layout.width[i % 2];
    auto* base = reinterpret_cast<char*>(layout.pools[i]);
    for (int j = 0; j < block.count; ++j) {
      auto [slot, begin, finish] = block.runs[j];
      if (slot < 0 || slot > layout.capacity - (finish - begin)) return -EINVAL;
      const auto start = plane + begin * width;
      const auto lo = std::max(start, offset);
      const auto hi = std::min(plane + finish * width, end);
      if (hi <= lo) continue;
      auto* src = base + slot * width + (lo - start);
      auto* dst = static_cast<char*>(block.host) + lo;
      if (kind == ACL_MEMCPY_HOST_TO_DEVICE) std::swap(dst, src);
      int rc = aclrtMemcpyAsync(dst, hi - lo, src, hi - lo, kind, stream);
      if (rc) return rc;
      ++block.copies;
    }
    plane += block.tokens * width;
  }
  return 0;
}
}  // namespace cascadekv::ascend
