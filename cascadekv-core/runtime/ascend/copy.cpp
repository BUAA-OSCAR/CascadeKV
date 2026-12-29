// SPDX-License-Identifier: Apache-2.0
#include "ascend/copy.h"
#include "ckv/shard.h"
#include <algorithm>
#include <cerrno>

namespace cascadekv::ascend {
Block Mapping::prepare(void* host, const int64_t* slots, int tokens, int skip,
                       uint64_t extent) {
  int count = 0;
  for (int t = skip; t < tokens;) {
    int next = t + 1;
    while (next < tokens && slots[next] == slots[next - 1] + 1) ++next;
    runs[count++] = {slots[t], t, next};
    t = next;
  }
  return {host, runs, count, tokens, 0, ckv::KVLayout::writer_tp(extent)};
}

// Each Ascend plane owns its own [slot][head bytes] tensor. Intersect
// shard rectangles with the runs of consecutive slots in that plane.
static int restore_shard(const Layout& layout, Block& b, uint64_t offset,
                         uint64_t size, device::Stream stream) {
  auto src = static_cast<const char*>(b.host);
  return ckv::plan_shard(
      b.writer_tp, layout.tp, layout.rank, layout.pools.size() * b.tokens,
      layout.width[0], offset, size, [&](const ckv::ShardCopy& c) -> int {
        const auto end = c.row + c.height;
        for (uint64_t i = c.row / b.tokens; i * b.tokens < end; ++i) {
          auto dst = reinterpret_cast<char*>(layout.pools[i]);
          const auto base = i * b.tokens;
          for (int j = 0; j < b.count; ++j) {
            const auto& run = b.runs[j];
            const auto lo = std::max(c.row, base + run.begin);
            const auto hi = std::min(end, base + run.end);
            if (lo >= hi) continue;
            if (run.slot < 0 ||
                run.slot + (run.end - run.begin) > layout.capacity)
              return -EINVAL;
            const auto slot = run.slot + (lo - base - run.begin);
            int rc = aclrtMemcpy2dAsync(
                dst + slot * c.dst_pitch + c.column, c.dst_pitch,
                src + c.source + (lo - c.row) * c.src_pitch, c.src_pitch,
                c.width, hi - lo, ACL_MEMCPY_HOST_TO_DEVICE, stream);
            if (rc) return rc;
            ++b.copies;
          }
        }
        return 0;
      });
}

int copy(const Layout& layout, Block& block, uint64_t offset, uint64_t size,
         aclrtMemcpyKind kind, device::Stream stream) {
  if (layout.tp && block.writer_tp && layout.tp != block.writer_tp)
    return restore_shard(layout, block, offset, size, stream);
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
