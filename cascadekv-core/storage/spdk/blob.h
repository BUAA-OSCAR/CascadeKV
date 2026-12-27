// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/profile.h"
#include <memory>

struct spdk_thread;

namespace ckv {
// Fixed thick blobs. This table contains no process-local SPDK pointers.
struct BlobAddress {
  uint64_t id;
  uint64_t logical;
};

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
