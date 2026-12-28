// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/chunk_sizing.h"
#include "ckv/staging.h"
#include <string>
#include <vector>

namespace ckv {
struct Profile;
void save_calibration(const Profile&);

constexpr uint64_t stripe = 128 * 1024;
constexpr uint64_t staging_page = 2ull << 20;
struct StorageOptions {
  static constexpr bool sparse_reads = false;
  static constexpr StagingLimits staging_limits{staging_page, 0, stripe};
  static constexpr unsigned default_qd = 4, max_qd = 256;
  std::vector<std::string> devices;
  uint32_t shm_id = 0;
  uint64_t offset_bytes = 0;
  bool create_blobstore = false;    // Refuse an existing Blobstore signature.
  std::string calibration_file;
  ChunkSizingInputs sizing{22, 24, 20, 1024, 1, 128};
};
inline uint64_t fence_count(uint64_t block) { return 1 + (block - 1) / stripe; }
struct Address {
  size_t device;
  uint64_t offset;
  uint32_t length;
};
inline Address locate(uint64_t logical, uint64_t left, size_t devices) {
  auto s = logical / stripe;
  return {s % devices, (s / devices) * stripe + logical % stripe,
          uint32_t(std::min(left, stripe - logical % stripe))};
}
}  // namespace ckv
