// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/pool.h"

namespace ckv {
Profile store_profile(Config);
// The test transport substitutes a private regular file for the NVMe qpairs.
// Both paths use the real Blobstore, blob map, snapshot codec and copier.
struct OfflineMedia {
  virtual ~OfflineMedia() = default;
  // Inspect prior MiB-aligned CKV headers on each physical namespace.
  // Test images represent only the requested range, without a prefix.
  virtual void check_prefix(void*) = 0;
  virtual void transfer(bool write, uint64_t logical, void* dma, size_t n) = 0;
};
std::unique_ptr<OfflineMedia> open_media(const Profile&);
}  // namespace ckv
