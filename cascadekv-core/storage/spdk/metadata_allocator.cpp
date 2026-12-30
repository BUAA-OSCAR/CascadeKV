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
}  // namespace ckv::catalog::detail
