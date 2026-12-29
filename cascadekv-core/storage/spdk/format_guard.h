// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "snapshot_format.h"
#include <stdexcept>

namespace ckv {
// SPDK's packed little-endian on-disk superblock. An earlier store may
// cover a completely zero target. Its aggregate size is a conservative
// bound per member even when the original stripe width is unknown.
inline uint64_t stored_bytes(const void* page) {
  auto* p = static_cast<const unsigned char*>(page);
  uint64_t bytes;
  uint32_t crc;
  std::memcpy(&bytes, p + 80, sizeof(bytes));
  std::memcpy(&crc, p + 4092, sizeof(crc));
  if (std::memcmp(p, "SPDKBLOB", 8) || !bytes ||
      crc != spdk_snapshot::crc(p, 4092))
    throw std::runtime_error("unverifiable SPDK Blobstore header");
  return bytes;
}
inline void check_prior_header(const void* page, uint64_t pos, uint64_t start) {
  auto* p = static_cast<const unsigned char*>(page);
  if (!pos && ((p[510] == 0x55 && p[511] == 0xaa) ||
               !std::memcmp(p + 512, "EFI PART", 8)))
    throw std::runtime_error("partitioned device: refusing mkfs");
  if (std::memcmp(p, "SPDKBLOB", 8)) return;
  const auto bytes = stored_bytes(page);
  if (pos >= start || bytes > start - pos)
    throw std::runtime_error(
        "range overlaps an earlier SPDK Blobstore at byte " +
        std::to_string(pos) + " aggregate bytes=" + std::to_string(bytes));
}
}  // namespace ckv
