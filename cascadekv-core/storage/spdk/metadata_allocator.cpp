// SPDX-License-Identifier: Apache-2.0
#include "directory_internal.h"

namespace ckv::catalog::detail {
uint64_t metadata_size(uint64_t capacity) {
  return snapshot_offset + Snapshot::reserved(capacity, stripe);
}

Id Directory::metadata_blob(uint64_t slot) const {
  return slot ? extensions.at(slot - 1) : root;
}

std::vector<bool> Directory::occupied() const {
  std::vector<bool> used(extensions.size() + 1);
  used[0] = true;
  for (const auto& e : entries)
    for (auto k = e.meta / cluster; k <= (e.meta + e.bytes - 1) / cluster; ++k)
      used.at(k) = true;
  return used;
}

void Directory::validate_space() {
  check(extensions.size() < cfg.store_gib, "metadata space exceeds store");
  first_fit(0, (extensions.size() + 1) * cluster);
  auto used = occupied();
  for (size_t i = 1; i < used.size(); ++i) {
    auto id = metadata_blob(i);
    check(used[i] == (id != SPDK_BLOBID_INVALID),
          "inconsistent metadata extension map");
    if (used[i]) claim(id);
  }
}

// Descriptors and snapshots can straddle nonadjacent physical blobs.
void Directory::transfer(const Entry& e, bool write, uint64_t off, void* data,
                         size_t n) {
  const auto limit = shared() ? e.bytes : cluster;
  check(off <= limit && n <= limit - off, "outside pool metadata");
  if (shared()) off += e.meta;
  while (n) {
    const auto id = shared() ? metadata_blob(off / cluster) : e.meta;
    const auto bytes = std::min<uint64_t>(n, cluster - off % cluster);
    io(write, addresses.at(id) + off % cluster, data, bytes);
    off += bytes;
    data = static_cast<char*>(data) + bytes;
    n -= bytes;
  }
}

Index Directory::index_for(const Entry& e) const {
  if (!shared()) return {{e.meta}, snapshot_offset};
  const auto begin = e.meta + snapshot_offset;
  Index index;
  index.offset = begin % cluster;
  for (auto k = begin / cluster; k <= (e.meta + e.bytes - 1) / cluster; ++k)
    index.blobs.push_back(metadata_blob(k));
  return index;
}

#ifdef CKV_POOL_OFFLINE
// Only allocate the clusters touched by a new pool. Holes from deleted
// pools preserve every other logical offset until the directory commits.
void Directory::reserve(Entry& e, uint64_t data_count) {
  const auto free = spdk_bs_free_cluster_count(bs);
  check(data_count <= free, "not enough space for pool and metadata");
  if (!shared()) {
    check(metadata_size(e.capacity) <= cluster,
          "pool index exceeds metadata blob");
    check(data_count < free && size(entries.size() + 1, 0) <= bank - page,
          "not enough space for pool and metadata");
    e.meta = allocate();
    return;
  }
  e.bytes = metadata_size(e.capacity);
  const auto limit = cfg.store_gib * cluster;
  e.meta = first_fit(e.bytes, limit);
  check(e.meta <= limit && e.bytes <= limit - e.meta,
        "metadata space exhausted");
  const auto last = (e.meta + e.bytes - 1) / cluster;
  if (extensions.size() < last) extensions.resize(last, SPDK_BLOBID_INVALID);
  check(size(entries.size() + 1, extensions.size()) <= bank - page,
        "directory full");
  const auto first = std::max<uint64_t>(1, e.meta / cluster);
  uint64_t needed = 0;
  for (auto k = first; k <= last; ++k)
    needed += metadata_blob(k) == SPDK_BLOBID_INVALID;
  check(needed <= free - data_count, "not enough space for pool and metadata");
  for (auto k = first; k <= last; ++k) {
    auto& id = extensions[k - 1];
    if (id == SPDK_BLOBID_INVALID) {
      id = allocate();
      claim(id);
    }
  }
}

std::vector<Id> Directory::detach_unused() {
  std::vector<Id> retired;
  auto used = occupied();
  for (size_t i = 0; i < extensions.size(); ++i) {
    auto& id = extensions[i];
    if (!used[i + 1] && id != SPDK_BLOBID_INVALID) {
      retired.push_back(id);
      id = SPDK_BLOBID_INVALID;
    }
  }
  while (!extensions.empty() && extensions.back() == SPDK_BLOBID_INVALID)
    extensions.pop_back();
  return retired;
}
#endif
}  // namespace ckv::catalog::detail
