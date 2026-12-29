// SPDX-License-Identifier: Apache-2.0
#include "directory_internal.h"
#include <cstdio>

namespace ckv::catalog::detail {
// Only the offline target links administrative operations. All descriptors
// and blob ownership claims have been checked before manage() is called.
void Directory::describe(const Entry& e, size_t blobs) const {
  std::printf(
      "pool=%s uuid=%s layout=%s capacity=%lu block_bytes=%lu blobs=%zu",
      e.name, hex(e.uuid).c_str(), e.layout, e.capacity, e.stride, blobs);
  if (shared())
    std::printf(" metadata_offset=%lu metadata_bytes=%lu", e.meta, e.bytes);
  std::putchar('\n');
}

bool Directory::manage(size_t selected) {
  const auto orphans = addresses.size() - referenced.size();
  const bool maintenance = cfg.action == Action::Audit ||
                           cfg.action == Action::Repair ||
                           cfg.action == Action::Reclaim;
  if (cfg.action == Action::List || cfg.action == Action::Check ||
      maintenance || orphans)
    std::printf("store=%s generation=%lu pools=%zu free_gib=%lu orphans=%zu\n",
                hex(header.store).c_str(), header.epoch, entries.size(),
                spdk_bs_free_cluster_count(bs), orphans);
  if (cfg.action == Action::List) {
    std::printf("store_gib=%lu\n", cfg.store_gib);
    if (shared()) {
      size_t count = 1;
      for (auto id : extensions) count += id != SPDK_BLOBID_INVALID;
      std::printf("directory_version=3 metadata_blobs=%zu (including super)\n",
                  count);
    } else {
      std::printf("directory_version=2 dedicated metadata blobs\n");
    }
    return true;
  }
  if (maintenance) {
    // All descriptors, blob references and locations were validated above.
    // Do not free any data until both directory copies are healthy.
    if (cfg.action == Action::Audit) {
      check(!degraded && !orphans, "directory needs attention");
    } else {
      check(cfg.confirm_store == hex(header.store),
            "store UUID does not match");
      if (cfg.action == Action::Repair) {
        if (degraded) publish();
        std::printf("directory %s generation=%lu orphans=%zu\n",
                    degraded ? "repaired" : "healthy", header.epoch, orphans);
      } else {
        check(!degraded,
              "repair both directory copies before reclaiming blobs");
        check(orphans && orphans == cfg.confirm_orphans,
              "orphan count changed");
        for (auto& pair : addresses)
          if (!referenced.count(pair.first)) release(pair.first);
        std::printf("reclaimed=%zu\n", orphans);
      }
    }
    return true;
  }
  if (cfg.action == Action::Check)
    check(!orphans && !degraded, "directory needs attention");
  if (cfg.action == Action::Create || cfg.action == Action::Delete)
    check(!degraded, "repair directory before changing pools");
  if (cfg.action == Action::Create) {
    check(selected == entries.size(), "pool name already exists");
    create();
    return true;
  }
  return false;
}

void Directory::erase_pool(size_t selected, const std::vector<Id>& ids) {
  const auto meta = entries.at(selected).meta;
  entries.erase(entries.begin() + selected);
  auto retired = shared() ? detach_unused() : std::vector<Id>{meta};
  publish();  // Both copies must forget these IDs before ANY reclamation.
  for (auto id : ids) release(id);
  for (auto id : retired) release(id);
}
}  // namespace ckv::catalog::detail
