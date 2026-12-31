// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "block.h"
#include "ckv/shard.h"

namespace cascadekv::device {
inline bool reshard(const TransferBlock& b, int shards) {
  return b.writer_tp && int(b.writer_tp) != shards;
}

inline bool valid_pages(const TransferBlock& b, int page, int64_t capacity) {
  if (!b.host || !b.slots || b.tokens != ckv::KVLayout::tokens || b.skip < 0 ||
      b.skip > b.tokens || page < 16 || b.tokens % page)
    return false;
  for (int t = 0; t < b.tokens; t += page) {
    auto slot = b.slots[t];
    if (slot < 0 || slot % page || slot / page >= capacity) return false;
    for (int i = 1; i < page; ++i)
      if (b.slots[t + i] != slot + i) return false;
    for (int i = 0; i < t; i += page)
      if (b.slots[i] == slot && i + page > b.skip) return false;
  }
  return true;
}

// A page-major shard is ordered [page][layer][K/V][token][head bytes].
template <class Copy>
int plan_pages(void* pool, TransferBlock& b, TransferRange range, int page,
               int tp, int rank, int64_t capacity, int layers, int pitch,
               Copy copy) {
  const size_t planes = 2 * layers;
  if (!pool || !valid_pages(b, page, capacity)) return -EINVAL;
  b.copies = 0;
  const uint64_t page_rows = page * planes;
  auto src = static_cast<const char*>(b.host);
  auto dst = static_cast<char*>(pool);
  return ckv::plan_shard(
      b.writer_tp ? b.writer_tp : tp, tp, rank, planes * b.tokens, pitch,
      range.offset, range.bytes, [&](const ckv::ShardCopy& c) -> int {
        for (uint64_t i = 0; i < c.height;) {
          const auto row = c.row + i;
          const auto first = row / page_rows * page;
          const auto in_page = row % page_rows;
          auto height = std::min(c.height - i, page_rows - in_page);
          if (first < size_t(b.skip)) {
            if (first + page <= size_t(b.skip)) {
              i += height;
              continue;
            }
            const auto t = row % page;
            height = std::min(height, page - t);
            if (first + t < size_t(b.skip)) {
              i += std::min(height, size_t(b.skip) - first - t);
              continue;
            }
          }
          const auto out_row = size_t(b.slots[first]) * planes + in_page;
          int status = copy(dst + out_row * c.dst_pitch + c.column, c.dst_pitch,
                            src + c.source + i * c.src_pitch, c.src_pitch,
                            c.width, height);
          if (status) return status;
          ++b.copies;
          i += height;
        }
        return 0;
      });
}
}  // namespace cascadekv::device
