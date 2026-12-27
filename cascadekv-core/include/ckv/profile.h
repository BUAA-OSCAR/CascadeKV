// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/chunk_sizing.h"
#include <cstdint>
#include <string>
#include <vector>

namespace ckv {
struct Profile {
  std::vector<std::string> devices;
  std::vector<int> cores;
  uint32_t ranks, capacity, shm_id;
  uint64_t block_bytes, offset_bytes;
  bool priority, replicated;
  double control_us = 20, ssd_gib_s = 22, h2d_gib_s = 24;
  bool recreate_blobstore = false;
  int snapshot_core = -1;
  uint32_t snapshot_interval_ms = 5000;
  uint32_t seq_kib = 1024, seq_max_kib = 0;
  std::string calibration_file;
  uint64_t calibration_limit() const;
  void save_calibration() const;
  ChunkSizingResult choice() const;
  uint32_t read_qd = 4;
  uint32_t shards() const { return replicated ? 1u : ranks; }
  uint64_t extent_count() const { return uint64_t(capacity) * shards(); }
  uint64_t chunk_bytes() const;
  std::string identity() const;
  std::string storage_identity() const;
  static Profile load(const char* path, bool fresh = false);
};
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
