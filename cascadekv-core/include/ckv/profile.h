// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "storage_options.h"
#include <vector>

namespace ckv {
struct Config;
struct Profile : StorageOptions {
  enum class Format { Pages, Mla, Other };
#ifdef CKV_URING
  Format format = Format::Pages;
#else
  Format format = Format::Other;
  struct SplitPlan {
    uint32_t slots;
    uint64_t private_bytes;
  };
  SplitPlan split_plan(uint64_t recovered) const;
#endif
  void resolve_kv(Config);
  bool mla_restore_high_priority = true;
  bool mla_batch_dma = true;
  uint64_t kbudget_bytes = 0;  // Per rank, zero disables the byte cap.
  static bool page_tp(uint64_t tp) {
    return tp == 1 || tp == 2 || tp == 4 || tp == 8;
  }
  bool portable() const { return format != Format::Other; }
  bool pages() const { return format == Format::Pages; }
  // Low 32 bits are the one-based extent. The high word is the
  // writer TP, persisted with the extent in the checksummed snapshot.
  uint64_t physical(uint64_t ref) const {
    return pages() ? uint32_t(ref) : ref;
  }
  uint64_t tagged(uint64_t id) const {
    return pages() ? (uint64_t(ranks) << 32) | id : id;
  }
  bool single_mla() const { return format == Format::Mla; }
  uint64_t disk_bytes() const { return pages() ? block_bytes * ranks : block_bytes; }
  bool primary_only() const { return single_mla() && ranks == 2; }
#ifdef CKV_URING
  uint64_t private_for(uint32_t rank) const {
    return primary_only() && rank ? 0 : private_staging;
  }
  // The high bits distinguish successive leases of one slot.
  static uint32_t mla_slot(uint64_t flight) { return flight & 0xffffu; }
  bool shared_reads() const { return ranks > 1; }
  bool shared_read(uint64_t ref) const {
    return shared_reads() && (single_mla() || (page_tp(ref >> 32) && (ref >> 32) < ranks));
  }
  std::string calibration_name() const;
  bool calibrated_pool = false;
  std::string validate_probe(int fd) const;
  void load_pool_calibration();
  // Both staging and file slots use the exact 4 KiB-aligned payload size.
  uint64_t slot_bytes() const { return block_bytes; }
#endif
  // Shared slots and private buffers together fit this TP group's budget.
  // Zero preserves older connector profiles with per-worker allocation.
  uint64_t staging_total = 0;
  uint64_t private_staging = 0;
  uint32_t mla_slots = 0;
  uint64_t mla_bytes() const { return uint64_t(mla_slots) * block_bytes; }
  uint32_t write_slots() const;
  std::vector<int> cores;
  uint32_t ranks, capacity;
  uint64_t block_bytes;
  bool priority, replicated;
  int snapshot_core = -1;
  uint32_t snapshot_interval_ms = 5000;
  uint32_t read_qd = default_qd;
  uint32_t shards() const {
#ifdef CKV_URING
    if (primary_only()) return 1;
#endif
    return replicated ? 1u : ranks;
  }
  // Staging and writer masks still describe the active session.
  uint32_t disk_shards() const {
#ifdef CKV_URING
    return 1;
#else
    return portable() ? 1 : shards();
#endif
  }
  uint64_t extent_count() const { return uint64_t(capacity) * disk_shards(); }
  uint64_t calibration_limit() const;
  uint64_t chunk_bytes() const;
  std::string identity() const;
  std::string storage_identity() const;
  static Profile load(const char* path, bool fresh = false);
  static Profile from_config(Config cfg, const char* path, bool fresh);
  static Profile service(int argc, char** argv);

 private:
  void load_storage(Config config, const char* path, bool fresh);
};
}  // namespace ckv
