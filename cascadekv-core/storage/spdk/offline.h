// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/pool.h"

namespace ckv {
// The test transport substitutes a private regular file for the NVMe qpairs.
// Both paths use the real Blobstore, blob map, snapshot codec and copier.
struct OfflineMedia {
  virtual ~OfflineMedia() = default;
  virtual void transfer(bool write, uint64_t logical, void* dma, size_t n) = 0;
};
std::unique_ptr<OfflineMedia> open_media(const Profile&);
}  // namespace ckv
