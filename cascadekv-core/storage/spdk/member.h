// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "directory_format.h"
#include <algorithm>

namespace ckv::member {
// Format v2 reserves one MiB at each end of the namespace. Both the
// directory and its generation record have a copy in each reservation.
constexpr uint64_t prefix = 1ull << 20, witness_offset = prefix / 2;
constexpr uint64_t signature = 0x325245424d564b43ULL;  // CKVMBER2
constexpr uint64_t witness_magic = 0x324e4547564b4343ULL;
inline void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}
inline uint64_t boundary(uint64_t size) {
  require(size >= 2 * prefix, "namespace too small for member records");
  return size / 4096 * 4096;
}
inline uint64_t limit(uint64_t size) { return boundary(size) - prefix; }
inline uint64_t mirror(uint64_t size) { return boundary(size) - 4096; }
inline uint64_t start(const Profile& p) { return std::max(prefix, p.offset_bytes); }
inline void size_store(Profile& p, uint64_t smallest) {
  const auto end = limit(smallest);
  require(start(p) < end, "no usable SPDK store range");
  size_named_store(p, end - (start(p) - p.offset_bytes));
}
inline uint64_t length(const Profile& p, size_t i) {
  const auto stripes = BlobPool::size(p) / stripe, n = p.devices.size();
  return (stripes / n + (i < stripes % n)) * stripe;
}
struct Range {
  catalog::UUID uuid;
  uint64_t begin, bytes, gib;
  uint32_t index, count, layout, pending;
};
struct Page {
  uint64_t magic, generation;
  uint32_t version, nsid, stripe_bytes, count;
  char serial[20], bdf[12];
  Range entries[71];
  // At most one replacement can be pending under the exclusive claim.
  catalog::UUID previous;
  unsigned char reserved[36];
  uint32_t crc;
};
struct Witness {
  uint64_t magic, generation, capacity;
  uint32_t directory_crc;
  unsigned char reserved[4064];
  uint32_t crc;
};
static_assert(sizeof(Range) == 56 && sizeof(Page) == 4096 && sizeof(Witness) == 4096);

inline uint32_t layout(const Profile& cfg) {
  const auto name = catalog::identity(cfg);
  return spdk_snapshot::crc(name.data(), name.size());
}
inline bool overlap(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
  return a < d && c < b;
}
template <class T> inline uint32_t checksum(const T& record) {
  return spdk_snapshot::crc(&record, offsetof(T, crc));
}
inline Witness stamp(const Page& page, uint64_t capacity) {
  Witness w{};
  w.magic = witness_magic;
  w.generation = page.generation;
  w.capacity = capacity;
  w.directory_crc = page.crc;
  w.crc = checksum(w);
  return w;
}
inline void verify(const Page& page, const std::string& serial,
                   const std::string& bdf, uint64_t size) {
  require(page.magic == signature && page.version == 2 && page.generation &&
          page.crc == checksum(page) && page.stripe_bytes == stripe && page.count &&
          page.count <= std::size(page.entries), "invalid member directory");
  require(serial.size() == sizeof(page.serial) && page.nsid == 1 &&
          !std::memcmp(page.serial, serial.data(), sizeof(page.serial)) &&
          bdf.size() == sizeof(page.bdf) &&
          !std::memcmp(page.bdf, bdf.data(), sizeof(page.bdf)),
          "member serial, namespace or BDF mismatch");
  unsigned pending = 0;
  for (uint32_t i = 0; i < page.count; ++i) {
    auto& r = page.entries[i];
    require(r.pending <= 1, "invalid pending state");
    pending += r.pending;
    require(pending <= 1, "multiple pending member updates");
    require(r.uuid != catalog::UUID{} && r.count && r.count <= 32 &&
            r.index < r.count && r.gib >= 4 && r.gib <= Profile::max_store_gib &&
            r.begin >= prefix && !(r.begin % prefix) && r.begin < limit(size) &&
            r.bytes <= limit(size) - r.begin &&
            r.bytes == (((r.gib << 30) / stripe + r.count - 1 - r.index) /
                        r.count) * stripe, "invalid member range");
    for (uint32_t j = 0; j < i; ++j) {
      auto& other = page.entries[j];
      require(r.uuid != other.uuid && !overlap(r.begin, r.begin + r.bytes,
              other.begin, other.begin + other.bytes), "conflicting member ranges");
    }
  }
  require(pending || page.previous == catalog::UUID{}, "unexpected previous UUID");
}
inline bool matches(const Range& r, const Profile& cfg, size_t index) {
  return r.begin == start(cfg) && r.index == index &&
         r.count == cfg.devices.size() && r.gib == cfg.store_gib &&
         r.bytes == length(cfg, index) && r.layout == layout(cfg);
}
struct Records {
  Page head{}, tail{};
  Witness first{}, last{};
  template <class Transport>
  Records(Transport& disk, size_t i, void* dma) {
    const auto size = disk.capacity(i);
    auto get = [&](uint64_t offset, auto& value) {
      disk.member_io(false, i, offset, dma, sizeof(value));
      std::memcpy(&value, dma, sizeof(value));
    };
    get(0, head);
    get(mirror(size), tail);
    get(witness_offset, first);
    get(boundary(size) - witness_offset, last);
  }
  bool empty() const {
    const Page p{};
    const Witness w{};
    return !std::memcmp(&head, &p, sizeof(p)) && !std::memcmp(&tail, &p, sizeof(p)) &&
           !std::memcmp(&first, &w, sizeof(w)) && !std::memcmp(&last, &w, sizeof(w));
  }
  // A witness is a commit record. Never pick an older directory just because
  // its checksum is good, nor a newer page that never reached a commit.
  const Page& select(const std::string& serial, const std::string& bdf,
                     uint64_t size, bool recovery = false) const {
    const Witness* newest = nullptr;
    for (const auto* w : {&first, &last}) {
      if (w->magic != witness_magic || checksum(*w) != w->crc) continue;
      require(w->capacity == size && w->generation, "namespace size or generation mismatch");
      if (newest && newest->generation == w->generation)
        require(newest->directory_crc == w->directory_crc, "conflicting generation records");
      if (!newest || w->generation > newest->generation) newest = w;
    }
    require(newest, "missing or invalid member generation records");
    auto valid = [&](const Page& p) {
      return p.generation == newest->generation && p.crc == newest->directory_crc &&
             checksum(p) == p.crc;
    };
    bool a = valid(head), b = valid(tail);
    require(a || b, "member directory generation mismatch or rollback");
    if (a && b) require(!std::memcmp(&head, &tail, sizeof(Page)),
                        "conflicting member directory copies");
    if (!recovery)
      require(a && b && !std::memcmp(&first, &last, sizeof(Witness)),
              "degraded member directory: use ckv-fsck --repair-members");
    const Page& chosen = a ? head : tail;
    verify(chosen, serial, bdf, size);
    return chosen;
  }
};
template <class Transport>
uint64_t resolve(Profile& cfg, Transport& disk, void* dma) {
  if (cfg.formatting() || cfg.action == Profile::Action::Probe ||
      cfg.action == Profile::Action::Members) return start(cfg);
  for (size_t i = 0; i < cfg.devices.size(); ++i) {
    Records records(disk, i, dma);
    auto& page = records.select(disk.serial(i), cfg.devices[i], disk.capacity(i));
    auto* end = page.entries + page.count;
    auto* r = std::find_if(page.entries, end, [&](const auto& entry) {
      return entry.begin == start(cfg);
    });
    require(r != end, "unregistered member range");
    require(!r->pending, "incomplete member update: recovery required");
    if (!i) {
      cfg.member_uuid = r->uuid;
      if (cfg.auto_store) cfg.store_gib = r->gib;
    }
    require(cfg.member_uuid == r->uuid && matches(*r, cfg, i),
            "wrong store member or geometry");
  }
  return start(cfg);
}
}  // namespace ckv::member
