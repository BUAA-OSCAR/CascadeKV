// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "directory.h"
#include "snapshot_format.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <utility>

namespace ckv::catalog {
using UUID = std::array<unsigned char, 16>;
using Id = uint64_t;
using Bytes = std::vector<unsigned char>;
constexpr size_t page = Snapshot::page, bank = snapshot_offset;
constexpr uint64_t root_v2 = 0x32524944564b4343ull;
constexpr uint64_t root_v3 = 0x33524944564b4343ull;

struct Header {
  uint64_t magic, epoch;
  UUID store;
  uint32_t count, payload_crc, header_crc, version;
  uint32_t extensions, reserved;  // v3 only
};
struct Entry {
  UUID uuid;
  uint64_t
      meta;  // v2: dedicated Blob ID. v3: byte offset in the metadata space.
  uint64_t stride, capacity;
  char name[96], layout[80];
  uint64_t bytes;  // v3 only, includes descriptor and both snapshot banks
};
constexpr size_t old_header = offsetof(Header, extensions);
constexpr size_t old_entry = offsetof(Entry, bytes);
static_assert(old_header == 48 && old_entry == 216);
static_assert(sizeof(Header) == 56 && sizeof(Entry) == 224);

inline size_t aligned(size_t n) {
  return (n + page - 1) / page * page;
}
inline void check(bool b, const char* msg) {
  if (!b) throw std::runtime_error(msg);
}

// Each mirror commits both the pool records and the ordered list of extension
// IDs. Slot zero is always the super blob, so it is never serialized again.
struct Image {
  Header header{};
  std::vector<Entry> entries;
  std::vector<Id> extensions;

  bool shared() const { return header.version == 3; }
  size_t row_size() const { return shared() ? sizeof(Entry) : old_entry; }
  size_t size(size_t count, size_t extra) const {
    return aligned(count * row_size() + extra * sizeof(Id));
  }
  uint32_t checksum() const {
    Header h = header;
    h.header_crc = 0;
    return spdk_snapshot::crc(&h, shared() ? sizeof(h) : old_header);
  }
  bool read(uint64_t off, const Transfer& io) {
    std::array<unsigned char, page> buf{};
    io(false, off, buf.data(), page);
    std::memcpy(&header, buf.data(), sizeof(header));
    auto& h = header;
    if (shared()) {
      if (h.magic != root_v3 || h.reserved) return false;
    } else {
      if (h.version != 2 || h.magic != root_v2) return false;
      h.extensions = h.reserved = 0;
    }
    if (!h.epoch || h.store == UUID{} || h.header_crc != checksum() ||
        size(h.count, h.extensions) > bank - page)
      return false;
    Bytes data(size(h.count, h.extensions));
    if (!data.empty()) io(false, off + page, data.data(), data.size());
    if (spdk_snapshot::crc(data.data(), data.size()) != h.payload_crc)
      return false;
    entries.resize(h.count);
    for (size_t i = 0; i < entries.size(); ++i)
      std::memcpy(&entries[i], data.data() + i * row_size(), row_size());
    extensions.resize(h.extensions);
    if (h.extensions)
      std::memcpy(extensions.data(), data.data() + entries.size() * row_size(),
                  extensions.size() * sizeof(Id));
    return true;
  }
  Bytes encode() {
    check(header.epoch < UINT64_MAX &&
              size(entries.size(), extensions.size()) <= bank - page,
          "directory full");
    Bytes payload(size(entries.size(), extensions.size()));
    for (size_t i = 0; i < entries.size(); ++i)
      std::memcpy(payload.data() + i * row_size(), &entries[i], row_size());
    if (!extensions.empty())
      std::memcpy(payload.data() + entries.size() * row_size(),
                  extensions.data(), extensions.size() * sizeof(Id));
    ++header.epoch;
    header.count = entries.size();
    header.extensions = extensions.size();
    header.payload_crc = spdk_snapshot::crc(payload.data(), payload.size());
    header.header_crc = checksum();
    return payload;
  }

  // No persistent free list. A sorted scan validates ownership and finds the
  // first usable gap. The directory mirrors permanently occupy the first 2 MiB.
  uint64_t first_fit(uint64_t need, uint64_t limit) const {
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.reserve(entries.size());
    for (const auto& e : entries) {
      check(e.meta % stripe == 0 && e.bytes && e.bytes % stripe == 0 &&
                e.meta < limit && e.bytes <= limit - e.meta,
            "invalid metadata range");
      ranges.emplace_back(e.meta, e.meta + e.bytes);
    }
    std::sort(ranges.begin(), ranges.end());
    uint64_t next = 2 * bank, fit = 0;
    for (auto [start, end] : ranges) {
      check(start >= next, "overlapping metadata ranges");
      if (!fit && start - next >= need) fit = next;
      next = end;
    }
    return fit ? fit : next;
  }
};
}  // namespace ckv::catalog
