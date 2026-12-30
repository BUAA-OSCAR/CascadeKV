// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "member.h"
#include "directory_internal.h"
#include "format_guard.h"
#include "offline.h"

namespace ckv::member {
// Complete all validation before the first write. Preserve the good copy
// during repair: never rewrite a page already equal to the desired bytes.
inline void persist(OfflineMedia& disk, size_t i, void* dma, const Page& page) {
  auto put = [&](uint64_t offset, const auto& value) {
    disk.member_io(false, i, offset, dma, sizeof(value));
    if (!std::memcmp(dma, &value, sizeof(value))) return;
    std::memcpy(dma, &value, sizeof(value));
    disk.member_io(true, i, offset, dma, sizeof(value));
    disk.member_io(false, i, offset, dma, sizeof(value));
    require(!std::memcmp(dma, &value, sizeof(value)), "member readback failed");
  };
  const auto size = disk.capacity(i);
  const auto witness = stamp(page, size);
  // Commit the tail before replacing the previous head. FUA and readback
  // order each step. The new directory becomes authoritative at step two.
  put(mirror(size), page);
  put(boundary(size) - witness_offset, witness);
  put(0, page);
  put(witness_offset, witness);
}

// Caller holds exclusive claims and audits the actual catalog through a
// read-only overlay. A pending replacement can resolve to the previous UUID
// before initialization, or the new UUID after initialization, never a guess.
template <class Audit>
void recover(Profile& cfg, OfflineMedia& media, void* dma, Audit audit) {
  const bool repair = !cfg.confirm_store.empty();
  if (repair) media.check_members(dma);
  std::vector<Page> pages(cfg.devices.size());
  std::vector<size_t> slots(pages.size());
  bool healthy = true;
  for (size_t i = 0; i < pages.size(); ++i) {
    Records raw(media, i, dma);
    const auto size = media.capacity(i);
    auto& p = pages[i];
    p = raw.select(media.serial(i), cfg.devices[i], size, true);
    const bool degraded = std::memcmp(&raw.head, &raw.tail, sizeof(Page)) ||
                          std::memcmp(&raw.first, &raw.last, sizeof(Witness));
    auto* end = p.entries + p.count;
    auto* r = std::find_if(p.entries, end, [&](const Range& entry) {
      return entry.begin == start(cfg);
    });
    require(r != end, "unregistered member range");
    if (!i && cfg.auto_store) {
      cfg.store_gib = r->gib;
      cfg.auto_store = false;
    }
    require(matches(*r, cfg, i), "wrong store member or geometry");
    slots[i] = r - p.entries;
    auto id = catalog::detail::hex(r->uuid);
    auto previous = catalog::detail::hex(p.previous);
    std::printf("member=%zu generation=%lu store=%s degraded=%d pending=%u previous=%s\n",
                i, p.generation, id.c_str(), degraded, r->pending,
                r->pending && p.previous != catalog::UUID{} ? previous.c_str() : "-");
    if (repair) {
      const bool old = r->pending && p.previous != catalog::UUID{} &&
                       cfg.confirm_store == previous;
      require(old || cfg.confirm_store == id, "store UUID does not match registered member");
      require(!r->pending || p.generation < UINT64_MAX, "member generation overflow");
    } else {
      if (!i) cfg.member_uuid = r->uuid;
      healthy = healthy && !degraded && !r->pending && r->uuid == cfg.member_uuid;
    }
  }
  if (!repair) {
    require(healthy, "member directory needs repair");
    return;
  }
  audit(cfg.confirm_store);
  for (size_t i = 0; i < pages.size(); ++i) {
    auto& p = pages[i];
    // Restore the current committed pair before publishing another generation.
    persist(media, i, dma, p);
    auto& r = p.entries[slots[i]];
    if (!r.pending) continue;
    if (cfg.confirm_store == catalog::detail::hex(p.previous)) r.uuid = p.previous;
    p.previous = {};
    r.pending = 0;
    ++p.generation;
    p.crc = checksum(p);
    persist(media, i, dma, p);
  }
  std::printf("member directories verified store=%s\n", cfg.confirm_store.c_str());
}

// Only used with all member locks held. No write occurs during planning.
class Registration {
  OfflineMedia& media;
  void* dma;
  std::vector<Page> pages;
  std::vector<size_t> slots;

  void plan(const Profile& cfg, size_t i) {
    const auto size = media.capacity(i);
    const auto sn = media.serial(i);
    const auto& bdf = cfg.devices[i];
    require(sn.size() == 20 && sn.find_first_not_of(' ') != std::string::npos &&
            bdf.size() == 12, "missing namespace identity");
    const auto begin = start(cfg), bytes = length(cfg, i);
    require(begin < limit(size) && bytes <= limit(size) - begin, "member range outside namespace");
    auto& page = pages[i];
    Records records(media, i, dma);
    if (records.empty()) {
      require(!cfg.force_format, "no registered store to replace");
      require(cfg.init_device, "unregistered member: --init-device required on dedicated devices");
      // Only fixed-size reservations are scanned by default.
      media.check_blank(i, 0, prefix, dma);
      media.check_blank(i, limit(size), boundary(size), dma);
      page.magic = signature;
      page.version = 2;
      page.nsid = 1;
      page.stripe_bytes = stripe;
      std::memcpy(page.serial, sn.data(), sn.size());
      std::memcpy(page.bdf, bdf.data(), bdf.size());
    } else {
      page = records.select(sn, bdf, size);
      for (size_t j = 0; j < page.count; ++j)
        require(!page.entries[j].pending, "incomplete member update: recovery required");
      require(!cfg.init_device, "--init-device refused on an already registered member");
    }
    require(page.generation < UINT64_MAX - 1, "member generation overflow");
    // Overlap protection is mandatory, independent of the optional data scan.
    std::vector<std::pair<uint64_t, uint64_t>> occupied;
    for (size_t j = 0; j < page.count; ++j) {
      auto& r = page.entries[j];
      if (overlap(r.begin, r.begin + r.bytes, begin, begin + bytes)) {
        require(cfg.force_format, "existing SPDK Blobstore overlaps requested range");
        require(matches(r, cfg, i), "member identity or range mismatch");
        require(catalog::detail::hex(r.uuid) == cfg.confirm_store,
                "store UUID does not match registered member");
        slots[i] = j;
        return;
      }
      if (cfg.check_zero) occupied.emplace_back(r.begin, r.begin + r.bytes);
    }
    require(!cfg.force_format, "no matching registered store to replace");
    require(page.count < std::size(page.entries), "member directory full");
    if (cfg.check_zero) {
      std::sort(occupied.begin(), occupied.end());
      auto cursor = prefix;
      for (auto [first, last] : occupied) {
        if (first >= begin) break;
        media.check_blank(i, cursor, first, dma);
        cursor = last;
      }
      media.check_blank(i, cursor, begin + bytes, dma);
    }
    slots[i] = page.count++;
    page.entries[slots[i]] = {{}, begin, bytes, cfg.store_gib, uint32_t(i),
                               uint32_t(cfg.devices.size()), layout(cfg), 0};
  }

 public:
  Registration(const Profile& cfg, OfflineMedia& disk, void* buffer)
      : media(disk), dma(buffer), pages(cfg.devices.size()), slots(pages.size()) {
    media.check_members(dma);
    media.transfer(false, 0, dma, stripe);
    check_target(cfg, dma);
    for (size_t i = 0; i < pages.size(); ++i) plan(cfg, i);
    // Reject unexpected contents before publishing pending membership, even
    // with --discard. Otherwise initialize_pool could fail after our first write.
    if (!cfg.force_format)
      media.check_blank(0, start(cfg), start(cfg) + sizeof(Page), dma);
  }
  // Persist a pending reservation on every member BEFORE discard or SPDK
  // initialization. Any interrupted transition fails closed, even on a subset.
  void publish(const catalog::UUID& uuid, bool pending) {
    for (size_t i = 0; i < pages.size(); ++i) {
      auto& p = pages[i];
      auto& entry = p.entries[slots[i]];
      p.previous = pending ? entry.uuid : catalog::UUID{};
      entry.uuid = uuid;
      entry.pending = pending;
      ++p.generation;
      p.crc = checksum(p);
      persist(media, i, dma, p);
    }
  }
};
}  // namespace ckv::member
