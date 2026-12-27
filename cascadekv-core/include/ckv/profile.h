// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "storage_options.h"
#include <vector>

namespace ckv {
struct Config;
struct Profile : StorageOptions {
  std::vector<int> cores;
  uint32_t ranks, capacity;
  uint64_t block_bytes;
  bool priority, replicated;
  int snapshot_core = -1;
  uint32_t snapshot_interval_ms = 5000;
  uint32_t read_qd = default_qd;
  uint32_t shards() const { return replicated ? 1u : ranks; }
  uint64_t extent_count() const { return uint64_t(capacity) * shards(); }
  uint64_t calibration_limit() const;
  uint64_t chunk_bytes() const;
  std::string identity() const;
  std::string storage_identity() const;
  static Profile load(const char* path, bool fresh = false);
  static Profile service(int argc, char** argv);

 private:
  void load_storage(Config config, const char* path, bool fresh);
};
}  // namespace ckv
