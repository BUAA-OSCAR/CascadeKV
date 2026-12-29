// SPDX-License-Identifier: Apache-2.0
#include "ckv/shard.h"
#include <stdexcept>
#include <vector>

namespace {
void check(bool ok) {
  if (!ok) throw std::runtime_error("incorrect TP shard mapping");
}

// Treat each byte as (row, global head offset), independently of the device
// page order. Every output byte must be written once from the current I/O.
void check_mapping(unsigned writer, unsigned reader, unsigned rank,
                   uint64_t global_pitch, uint64_t chunk) {
  constexpr uint64_t rows = 2 * 3 * ckv::KVLayout::tokens;
  const auto src = global_pitch / writer, dst = global_pitch / reader;
  const auto bytes = rows * dst;
  std::vector<bool> seen(bytes);
  for (uint64_t pos = 0; pos < bytes; pos += chunk) {
    const auto len = std::min(chunk, bytes - pos);
    auto input = ckv::page_range(bytes, reader, rank, writer, pos, len);
    auto verify = [&](const ckv::ShardCopy& c) {
      check(c.src_pitch == src && c.dst_pitch == dst);
      check(c.column + c.width <= dst && c.row + c.height <= rows);
      for (uint64_t i = 0; i < c.height; ++i) {
        const auto from = input.source + c.source + i * src;
        const auto to = (c.row + i) * dst + c.column;
        check(from >= input.offset &&
              from + c.width <= input.offset + input.length);
        check(from / src % rows == c.row + i);
        check(from / (rows * src) * src + from % src == rank * dst + c.column);
        check(from % src + c.width <= src);
        for (uint64_t j = to; j < to + c.width; ++j) {
          check(!seen[j]);
          seen[j] = true;
        }
      }
      return 0;
    };
    check(ckv::plan_shard(writer, reader, rank, rows, dst, pos, len, verify) ==
          0);
  }
  check(std::all_of(seen.begin(), seen.end(), [](bool v) { return v; }));
}
}  // namespace

int main() {
  using Layout = ckv::KVLayout;
  constexpr uint64_t last = UINT32_MAX;
  for (unsigned writer : {0, 1, 2, 4, 8}) {
    for (uint64_t id : {uint64_t{1}, uint64_t{1} << 31, last}) {
      auto ref = Layout::pack_extent(writer, id);
      check(ref == ((uint64_t(writer) << 56) | id));
      check(Layout::writer_tp(ref) == writer && Layout::extent_id(ref) == id);
    }
  }
  for (unsigned bit = 32; bit < 56; ++bit)
    check(!Layout::extent_id(Layout::pack_extent(2, 1) | (1ull << bit)));
  auto invalid = [](uint64_t writer, uint64_t id) {
    try {
      Layout::pack_extent(writer, id);
      return false;
    } catch (const std::invalid_argument&) {
      return true;
    }
  };
  check(invalid(1, 0) && invalid(2, last + 1) && invalid(257, 1));
  for (unsigned writer : {1, 2, 4, 8})
    for (unsigned reader : {1, 2, 4, 8})
      for (unsigned rank = 0; rank < reader; ++rank) {
        // Consecutive blocks rotate within their own writer group.
        const unsigned group = std::max(1u, reader / writer);
        const auto base = rank / group * group;
        for (unsigned id = 1; id <= group * 2; ++id)
          check(ckv::shared_read_owner(id, writer, reader, rank) ==
                base + id % group);
        check_mapping(writer, reader, rank, 2048, 1 << 20);
        check_mapping(writer, reader, rank, 1536, 4096);  // partial rows
      }
}
