// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/profile.h"
#include "ckv/io.h"
#include <functional>
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <cstring>

struct spdk_thread;

namespace ckv {
// One entry per KV block, indexed by extent ID - 1. Several entries
// can refer to the same thick blob. No process-local SPDK pointers.
struct SPDKStorageAddress {
  uint64_t blob_id;  // Actual SPDK Blob ID, including its generation.
  uint64_t logical;  // Block start in bytes on the logical device.
};

// CKV2 persists the one-based slot in descriptor order. Only CKV1 has
// a sorted, one-blob-per-extent table and needs a reverse lookup.
class SPDKStorageMap {
  const SPDKStorageAddress* entries;
  size_t count;
  bool named;

  uint64_t checked(uint64_t ref) const {
    if (!ref || ref > count) throw std::runtime_error("invalid SPDK extent ID");
    return ref;
  }

 public:
  SPDKStorageMap(const Profile& cfg, const SPDKStorageAddress* map)
      : entries(map), count(cfg.extent_count()), named(cfg.named_store()) {}
  uint64_t persistent_id(uint64_t ref) const {
    checked(ref);
    return named ? ref : entries[ref - 1].blob_id;
  }
  uint64_t runtime_id(uint64_t id) const {
    if (named) return checked(id);
    auto end = entries + count;
    auto it = std::lower_bound(
        entries, end, id, [](auto& a, uint64_t x) { return a.blob_id < x; });
    if (it == end || it->blob_id != id)
      throw std::runtime_error("unknown KVCache blob");
    return it - entries + 1;
  }
};

// Check only the first 4 KiB of the configured range. SPDK validates the
// type and CRC on load. A failed load must never fall back to creation.
template <class Read>
bool initialize_pool(const Profile& cfg, uint64_t pages, void* buffer,
                     size_t bytes, Read read) {
  if (!pages || !buffer || bytes < 4096)
    throw std::invalid_argument("invalid Blobstore verification range");
  read(0, 1);
  const bool exists = std::memcmp(buffer, "SPDKBLOB", 8) == 0;
  if (cfg.create_blobstore && exists)
    throw std::runtime_error("refusing to overwrite an existing SPDK Blobstore");
  if (!cfg.create_blobstore && !exists)
    throw std::runtime_error(
        "no SPDK Blobstore found; --create-blobstore can overwrite existing data");
  return cfg.create_blobstore;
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
      snapshot_tag;  // Empty for CKV1, bound to store and pool UUIDs in CKV2.
  static uint64_t size(const Profile& cfg);
  static std::unique_ptr<BlobPool> open(Profile&, BlobDisk&,
                                        SPDKStorageAddress* map,
                                        spdk_thread* owner = nullptr);
  static void complete(void* token, int status);
  virtual void checkpoint(bool write, uint64_t offset, void* data,
                          size_t bytes) = 0;
  virtual ~BlobPool() = default;
};
// The standalone calibrator owns the primary exclusively for this callback.
void with_calibration_pool(const Profile&,
                           const std::function<void(ckv_io_t*, BlobPool&, const SPDKStorageAddress*)>&);
}  // namespace ckv
