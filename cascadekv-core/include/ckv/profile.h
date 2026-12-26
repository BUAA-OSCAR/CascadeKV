// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace ckv {
#ifdef CKV_URING
// Estimate one scatter/gather segment per base page, without assuming
// adjacent physical pages. Round down so power-of-two sizing fits the limit.
inline uint32_t queue_seq_kib(uint32_t fallback, uint64_t max_kib,
                              uint64_t hw_kib, uint64_t segments,
                              uint64_t segment_bytes, uint64_t page_bytes) {
  uint64_t limit = fallback;
  if (max_kib) limit = std::min(limit, max_kib);
  if (hw_kib) limit = std::min(limit, hw_kib);
  if (segments && segment_bytes)
    limit = std::min(limit, segments * std::min(segment_bytes, page_bytes) / 1024);
  uint32_t seq = 4;
  while (seq <= limit / 2) seq *= 2;
  return seq;
}
#endif
struct Profile {
#ifdef CKV_URING
  std::string storage_path;
  uint64_t kbudget_bytes = 0;  // Per rank, zero disables byte admission.
  // Both staging and file slots use the exact 4 KiB-aligned payload size.
  uint64_t slot_bytes() const { return block_bytes; }
#endif
  std::vector<std::string> devices;
  std::vector<int> cores;
  uint32_t ranks, capacity, shm_id;
  uint64_t block_bytes, offset_bytes;
  bool priority, replicated;
  double control_us = 20, ssd_gib_s = 22, h2d_gib_s = 24;
  bool recreate_blobstore = false;
  int snapshot_core = -1;
  uint32_t snapshot_interval_ms = 5000;
  uint32_t seq_kib = 1024;
  uint32_t read_qd = 4;
  uint32_t shards() const { return replicated ? 1u : ranks; }
  uint64_t extent_count() const { return uint64_t(capacity) * shards(); }
  uint64_t chunk_bytes() const;
  std::string identity() const;
  std::string storage_identity() const;
  static Profile load(const char* path);
};
constexpr uint64_t max_pieces = 32;
constexpr uint64_t stripe = 128 * 1024;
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
