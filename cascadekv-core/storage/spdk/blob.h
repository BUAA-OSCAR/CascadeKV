// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/profile.h"
#include "ckv/io.h"
#include <functional>
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <cstring>

namespace ckv {
// One entry per KV block, indexed by extent ID - 1. Several entries
// can refer to the same thick blob. No process-local SPDK pointers.
struct SPDKStorageAddress {
  uint64_t blob_id;  // Actual SPDK Blob ID, including its generation.
  uint64_t logical;  // Block start in bytes on the logical device.
};

// Snapshots persist one-based slots in descriptor order, independent of Blob IDs.
inline uint64_t checked_extent(size_t count, uint64_t id) {
  if (!id || id > count)
    throw std::runtime_error("invalid SPDK extent ID");
  return id;
}

// OfflinePool scans the full range under the device claim before creation.
// Recheck the header here. Never create on a failed load.
template <class Read>
bool initialize_pool(const Profile& cfg, uint64_t pages, void* buffer,
                     size_t bytes, Read read) {
  if (!pages || !buffer || bytes < 4096)
    throw std::invalid_argument("invalid Blobstore verification range");
  read(0, 1);
  const bool exists = std::memcmp(buffer, "SPDKBLOB", 8) == 0;
  if (cfg.formatting()) {
    auto* p = static_cast<const unsigned char*>(buffer);
    if (std::any_of(p, p + 4096, [](auto byte) { return byte != 0; }))
      throw std::runtime_error("refusing to format nonzero store header");
    return true;
  }
  if (!exists)
    throw std::runtime_error("no SPDK Blobstore found. Check the profile and range.");
  return false;
}

// Equal striping is limited by the smallest namespace, after the per-drive
// offset. Count complete stripes before rounding the aggregate down to GiB.
inline void size_named_store(Profile& cfg, uint64_t smallest) {
  if (!cfg.auto_store) return;
  if (cfg.devices.empty() || smallest <= cfg.offset_bytes)
    throw std::invalid_argument("no usable SPDK store range");
  constexpr uint64_t stripes_per_gib = (1ull << 30) / stripe;
  const auto stripes = (smallest - cfg.offset_bytes) / stripe;
  cfg.store_gib = std::min<uint64_t>(Profile::max_store_gib,
                                     stripes * cfg.devices.size() / stripes_per_gib);
  if (cfg.store_gib < 4)
    throw std::invalid_argument("SPDK store needs at least 4 GiB");
}

struct BlobDisk {
  virtual void submit(bool write, uint64_t offset, void* data, size_t bytes,
                      void* token) = 0;
  virtual void poll_disk() = 0;
  virtual ~BlobDisk() = default;
};

// The primary owns all Blobstore handles. Workers may use the immutable
// cluster map until all I/O drains, before the primary unloads the store.
struct BlobPool {
  std::string
      snapshot_tag;  // Bound to the store and pool UUIDs.
  static uint64_t size(const Profile& cfg);
  static std::unique_ptr<BlobPool> open(Profile&, BlobDisk&,
                                        SPDKStorageAddress* map);
  static void complete(void* token, int status);
  virtual void checkpoint(bool write, uint64_t offset, void* data,
                          size_t bytes) = 0;
  virtual ~BlobPool() = default;
};
// The standalone calibrator owns the primary exclusively for this callback.
void with_calibration_pool(const Profile&,
                           const std::function<void(ckv_io_t*, BlobPool&)>&);
}  // namespace ckv
