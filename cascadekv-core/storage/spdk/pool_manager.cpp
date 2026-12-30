// SPDX-License-Identifier: Apache-2.0
#include "directory_internal.h"

namespace ckv::catalog::detail {
uint64_t containers(uint64_t capacity, uint64_t stride) {
  check(capacity && capacity <= INT32_MAX && stride && stride <= cluster &&
            !(stride % page),
        "bad pool geometry");
  auto n = 1 + (capacity - 1) / (cluster / stride);
  check(n <= (bank - page) / sizeof(Id), "pool descriptor too large");
  return n;
}
std::vector<Id> Directory::descriptor(const Entry& e) {
  auto n = containers(e.capacity, e.stride);
  if (shared()) {
    check(e.bytes == metadata_size(e.capacity), "wrong metadata reservation");
  } else {
    claim(e.meta);
    check(metadata_size(e.capacity) <= cluster,
          "pool index exceeds metadata blob");
  }
  Bytes buf(page + aligned(n * sizeof(Id)));
  transfer(e, false, 0, buf.data(), buf.size());
  Descriptor d{};
  std::memcpy(&d, buf.data(), sizeof(d));
  auto checksum = d.checksum;
  d.checksum = 0;
  std::memcpy(buf.data(), &d, sizeof(d));
  check(d.magic == pool_magic && d.store == header.store && d.uuid == e.uuid &&
            d.capacity == e.capacity && d.stride == e.stride && d.count == n &&
            !std::memcmp(d.layout, e.layout, sizeof(e.layout)) &&
            spdk_snapshot::crc(buf.data(), buf.size()) == checksum,
        "invalid pool descriptor or blob list");
  std::vector<Id> ids(n);
  std::memcpy(ids.data(), buf.data() + page, n * sizeof(Id));
  for (auto id : ids) claim(id);
  return ids;
}

size_t Directory::scan(std::vector<Id>& ids) {
  load();
  std::set<std::string> names;
  std::set<UUID> uuids;
  size_t selected = entries.size();
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& e = entries[i];
    check(e.name[0] && !e.name[sizeof(e.name) - 1] && e.layout[0] &&
              !e.layout[sizeof(e.layout) - 1] && names.insert(e.name).second &&
              e.uuid != UUID{} && uuids.insert(e.uuid).second,
          "bad directory entry");
    auto data = descriptor(e);
    if (e.name == cfg.pool_name) {
      selected = i;
      ids = std::move(data);
    }
  }
  return selected;
}

const Entry& Directory::checked_entry(size_t selected) const {
  check(selected < entries.size(), "named pool not found");
  const auto& e = entries[selected];
  check(e.capacity == cfg.capacity && e.stride == cfg.disk_bytes() &&
            cfg.shape_id() == e.layout,
        "incompatible named pool geometry");
  return e;
}

Index Directory::select(SPDKStorageAddress* map, std::string& tag) {
  std::vector<Id> ids;
  const auto selected = scan(ids);
  return bind(checked_entry(selected), ids, map, tag);
}

Index Directory::bind(const Entry& e, const std::vector<Id>& ids,
                      SPDKStorageAddress* map, std::string& tag) {
  // Stable one-based pool extents, independent of SPDK Blob IDs and writer TP.
  // The ordinary qpair path continues to index one address per logical block.
  auto per = cluster / e.stride;
  uint64_t i = 0;
  for (auto id : ids) {
    const auto base = addresses.at(id);
    for (uint64_t j = 0; j < per && i < e.capacity; ++j, ++i)
      map[i] = {id, base + j * e.stride};
  }
  check(i == e.capacity, "incomplete named pool mapping");
  tag = "/" + hex(header.store) + "/" + hex(e.uuid);
  return index_for(e);
}
}  // namespace ckv::catalog::detail
