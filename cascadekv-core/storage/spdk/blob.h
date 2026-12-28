// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/profile.h"
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <cstring>

struct spdk_thread;

namespace ckv {
// Fixed thick blobs. This table contains no process-local SPDK pointers.
struct BlobAddress {
  uint64_t id;
  uint64_t logical;
};

inline uint64_t blob_ref(const BlobAddress* map, size_t count, uint64_t id) {
  auto end = map + count;
  auto it = std::lower_bound(map, end, id,
                             [](auto& a, uint64_t x) { return a.id < x; });
  if (it == end || it->id != id) throw std::runtime_error("unknown KVCache blob");
  return it - map + 1;
}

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

struct BlobDisk {
  virtual void submit(bool write, uint64_t offset, void* data, size_t bytes,
                      void* token) = 0;
  virtual void poll_disk() = 0;
  virtual ~BlobDisk() = default;
};

// The primary owns all Blobstore handles. Workers may use the immutable
// cluster map until all I/O drains, before the primary unloads the store.
struct BlobPool {
  static uint64_t size(const Profile& cfg);
  static std::unique_ptr<BlobPool> open(const Profile&, BlobDisk&,
                                        BlobAddress* map,
                                        spdk_thread* owner = nullptr);
  static void complete(void* token, int status);
  virtual void checkpoint(bool write, uint64_t offset, void* data,
                          size_t bytes) = 0;
  virtual ~BlobPool() = default;
};
}  // namespace ckv
