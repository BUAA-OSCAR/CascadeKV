// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "directory.h"
#include "snapshot_format.h"
#include <array>
#include <cstdio>
#include <stdexcept>

namespace ckv {
// Read the aggregate store size from SPDK's little-endian superblock.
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
inline std::array<char, 16> store_type(const Profile& cfg) {
  const auto id = catalog::identity(cfg);
  std::array<char, 16> type{};
  std::snprintf(type.data(), type.size(), "CKV2-%08x",
                spdk_crc32c_update(id.data(), id.size(), UINT32_MAX));
  return type;
}

// Check common signatures in the first stripe of a namespace or target.
// Registered ranges are checked separately. --protect adds exclusions.
inline void check_signatures(const unsigned char* p) {
  if ((p[510] == 0x55 && p[511] == 0xaa) ||
      !std::memcmp(p + 512, "EFI PART", 8) ||
      !std::memcmp(p + 4096, "EFI PART", 8))
    throw std::runtime_error("partitioned device: refusing mkfs");
  if (!std::memcmp(p, "\xfc\x4e\x2b\xa9", 4) ||
      !std::memcmp(p + 4096, "\xfc\x4e\x2b\xa9", 4) ||
      !std::memcmp(p + 512, "LABELONE", 8))
    throw std::runtime_error("RAID or LVM signature: refusing mkfs");
  if (!std::memcmp(p, "XFSB", 4) || !std::memcmp(p + 1024 + 56, "\x53\xef", 2) ||
      !std::memcmp(p + 65536 + 64, "_BHRfS_M", 8) ||
      !std::memcmp(p, "LUKS\xba\xbe", 6))
    throw std::runtime_error("filesystem or LUKS signature: refusing mkfs");
}

inline void check_target(const Profile& cfg, const void* buffer) {
  auto* p = static_cast<const unsigned char*>(buffer);
  check_signatures(p);
  if (std::memcmp(p, "SPDKBLOB", 8)) {
    if (cfg.force_format)
      throw std::runtime_error("missing or damaged SPDK Blobstore header");
    return;
  }
  if (!cfg.force_format)
    throw std::runtime_error("existing SPDK Blobstore: use --force to replace");
  // SPDK superblock bstype at byte 56 covers the ordered BDFs, offset and size.
  const auto type = store_type(cfg);
  if (stored_bytes(p) != BlobPool::size(cfg) ||
      std::memcmp(p + 56, type.data(), type.size()))
    throw std::runtime_error("existing store identity or range mismatch");
}
}  // namespace ckv
