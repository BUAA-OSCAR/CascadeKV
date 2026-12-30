// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/pool.h"

namespace ckv {
Profile store_profile(Config);
// The test transport substitutes a private regular file for the NVMe qpairs.
// Both paths use the real Blobstore, blob map, snapshot codec and copier.
struct OfflineMedia {
  virtual ~OfflineMedia() = default;
  virtual uint64_t capacity(size_t i) const = 0;
  virtual std::string serial(size_t i) const = 0;
  virtual void member_io(bool write, size_t i, uint64_t offset, void* dma,
                         size_t bytes) = 0;
  virtual void check_blank(size_t i, uint64_t begin, uint64_t end, void* dma);
  virtual void check_members(void*) {}
  virtual void discard_range() = 0;
  virtual void transfer(bool write, uint64_t logical, void* dma, size_t n) = 0;
};
std::unique_ptr<OfflineMedia> open_media(Profile&);
}  // namespace ckv
