// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/layout.h"
#include <algorithm>
#include <cerrno>

namespace ckv {
// Reads accept any compatible source. New writes use the live layout.
inline int check_shard_access(const KVLayout& kv, uint32_t rank, uint64_t ref,
                              bool write) {
  const auto stored = kv.stored_shards(ref);
  if (!kv.valid_writer(stored) || (write && stored != kv.shards()))
    return -EINVAL;
  return write && !kv.writes(rank) ? -EPERM : 0;
}

inline bool valid_staged_write(const KVLayout& kv, uint32_t rank, uint64_t off,
                               uint64_t pos, uint64_t len) {
  return !pos && len == kv.block_bytes &&
         off % kv.disk_bytes() == kv.shard(rank) * kv.block_bytes;
}

// A portable block stores consecutive physical shards in order. Several
// readers can share one wider source, or one reader can merge several shards.
struct PageRange {
  uint64_t offset, length, source;
};
inline PageRange page_range(uint64_t bytes, uint32_t reader, uint32_t rank,
                            uint32_t writer, uint64_t pos, uint64_t length) {
  const uint64_t ratio = reader > writer ? reader / writer : 1;
  const uint64_t source = (rank / ratio) * ratio * bytes;
  return {source + pos * ratio, length * ratio, source};
}

// Logical offsets are per worker. A wider stored shard is read once into
// the same source window by all its readers, including their replicas.
inline PageRange shard_range(const KVLayout& kv, uint32_t rank, uint64_t ref,
                             uint64_t pos, uint64_t length) {
  return page_range(kv.block_bytes, kv.shards(), kv.shard(rank),
                    kv.stored_shards(ref), pos, length);
}

// Source is relative to the worker's host window. The destination row
// is logical: CUDA maps it to a page and Ascend to a layer and K/V plane.
struct ShardCopy {
  uint64_t source, row, column, width, height, src_pitch, dst_pitch;
};

// Emit rectangles, never a descriptor per token. A chunk can start or end
// inside a row, including in the columns owned by another rank.
template <class Emit>
int plan_shard(uint32_t writer, uint32_t reader, uint32_t rank, uint64_t rows,
               uint64_t pitch, uint64_t offset, uint64_t length, Emit emit) {
  if (!KVLayout::page_tp(writer) || !KVLayout::page_tp(reader) ||
      rank >= reader || !rows || !pitch || pitch * reader % writer || !length ||
      offset >= rows * pitch || length > rows * pitch - offset)
    return -EINVAL;
  const auto src_pitch = pitch * reader / writer;
  const auto width = std::min(src_pitch, pitch);
  const auto x = rank * pitch % src_pitch;
  auto range = page_range(rows * pitch, reader, rank, writer, offset, length);
  auto pos = range.offset - range.source;
  const auto end = pos + range.length;
  while (pos < end) {
    const auto index = pos / src_pitch;
    const auto row = index % rows;
    const auto start = index * src_pitch + x;
    if (start >= end) break;
    if (pos >= start + width) {
      pos = (index + 1) * src_pitch;
      continue;
    }
    const auto lo = std::max(pos, start);
    const auto n = std::min(end, start + width) - lo;
    const auto height =
        n == width ? std::min(rows - row, 1 + (end - start - width) / src_pitch)
                   : 1;
    const auto column = (index / rows) * width + lo - start;
    int rc = emit(ShardCopy{lo, row, column, n, height, src_pitch, pitch});
    if (rc) return rc;
    pos = (index + height) * src_pitch;
  }
  return 0;
}
}  // namespace ckv
