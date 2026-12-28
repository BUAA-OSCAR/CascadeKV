// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/chunk_sizing.h"
#include <string>
#include <vector>

namespace ckv {
struct Profile;
void save_calibration(const Profile&);

struct StorageOptions {
  static constexpr unsigned default_qd = 4, max_qd = 256;
  std::vector<std::string> devices;
  uint32_t shm_id = 0;
  uint64_t offset_bytes = 0;
  bool create_blobstore = false;    // Refuse an existing Blobstore signature.
  bool recreate_blobstore = false;  // Destructive AE compatibility flag.
  std::string calibration_file;
  ChunkSizingInputs sizing{22, 24, 20, 1024, 1, 128};
};
constexpr uint64_t stripe = 128 * 1024;
constexpr uint64_t staging_page = 2ull << 20;
inline uint64_t fence_count(uint64_t block) { return 1 + (block - 1) / stripe; }
// A portable blob contains consecutive page-major shards from its writer.
// A split group shares one source shard. Merge reads remain contiguous.
struct PageRange {
  uint64_t offset, length, source;
};
inline PageRange page_range(uint64_t bytes, uint32_t reader, uint32_t rank,
                            uint32_t writer, uint64_t pos, uint64_t length) {
  const uint64_t ratio = reader > writer ? reader / writer : 1;
  const uint64_t source = (rank / ratio) * ratio * bytes;
  return {source + pos * ratio, length * ratio, source};
}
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
