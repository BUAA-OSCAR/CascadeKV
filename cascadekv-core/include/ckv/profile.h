// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "storage_options.h"
#include "ckv/staging.h"
#include <vector>

namespace ckv {
struct Config;
struct Profile : StorageOptions, KVLayout {
  StagingPlan staging;
  uint64_t private_for(uint32_t rank) const {
    return sparse_reads && primary_only() && rank ? 0 : staging.private_bytes;
  }
  uint64_t mla_bytes() const {
    return uint64_t(staging.mla_slots) * block_bytes;
  }
  uint64_t write_bytes() const {
    return staging.writes * block_bytes * shards();
  }
  bool mla_restore_high_priority = true;
  bool mla_batch_dma = false;
  std::vector<int> cores;
  bool priority;
  int snapshot_core = -1;
  uint32_t snapshot_interval_ms = 5000;
  uint32_t read_qd = default_qd;
  uint64_t calibration_limit() const;
  uint64_t chunk_bytes() const;
  std::string identity() const;
  std::string storage_identity(bool session = false) const;
  static Profile load(const char* path);
  static Profile from_config(Config cfg, const char* path);
  static Profile service(int argc, char** argv);

 private:
  std::string session_suffix() const;
  void load_storage(Config config, const char* path);
};
}  // namespace ckv
