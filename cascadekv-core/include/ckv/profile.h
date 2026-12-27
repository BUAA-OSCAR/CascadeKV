// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace ckv {
struct Profile {
#ifdef CKV_URING
  std::string storage_path;
  enum class Format { V2, Native, Qwen, Mla, Pages };
  bool pages() const { return format == Format::Pages; }
  // Low 32 bits are the one-based file extent. The high word is the
  // writer TP, persisted with the extent in the checksummed snapshot.
  static bool page_tp(uint64_t tp) {
    return tp == 1 || tp == 2 || tp == 4 || tp == 8;
  }
  uint64_t physical(uint64_t ref) const {
    return pages() ? uint32_t(ref) : ref;
  }
  uint64_t tagged(uint64_t id) const {
    return pages() ? (uint64_t(ranks) << 32) | id : id;
  }
  Format format = Format::V2;
  bool global_heads() const { return format == Format::Qwen; }
  bool single_mla() const { return format == Format::Mla; }
  uint64_t disk_bytes() const { return (global_heads() || pages()) ? block_bytes * ranks : block_bytes; }
  // Session only. The high bits distinguish successive leases of one slot.
  // Host staging budget across the TP group, including write slots and fences.
  // Zero keeps the connector's existing per-worker allocation.
  uint64_t staging_total = 0;
  uint64_t private_staging = 0;
  uint32_t mla_slots = 0;
  bool primary_only() const { return single_mla() && ranks == 2; }
  uint64_t private_for(uint32_t rank) const {
    return primary_only() && rank ? 0 : private_staging;
  }
  uint32_t write_slots() const;
  static uint32_t mla_slot(uint64_t flight) { return flight & 0xffffu; }
  uint64_t mla_bytes() const { return uint64_t(mla_slots) * block_bytes; }
  bool shared_reads() const { return ranks > 1 && (pages() || single_mla()); }
  bool shared_read(uint64_t ref) const {
    return shared_reads() && (single_mla() || (page_tp(ref >> 32) && (ref >> 32) < ranks));
  }
  std::string calibration_name() const;
  // Only the metadata owner executes a pending request, under the pool lock.
  std::string calibration_input;
  bool calibrated_pool = false;
  bool auto_calibrate = true;
  std::string validate_probe(int fd) const;
  bool load_pool_calibration();
  static Profile load(const char* path);
  uint64_t paper_chunk_bytes = 0;
  bool mla_restore_high_priority = false;
  uint64_t kbudget_bytes = 0;  // Per rank, zero disables byte admission.
  // Both staging and file slots use the exact 4 KiB-aligned payload size.
  uint64_t slot_bytes() const { return block_bytes; }
#endif
  std::vector<std::string> devices;
  std::vector<int> cores;
  uint32_t ranks, capacity, shm_id;
  uint64_t block_bytes, offset_bytes;
  bool priority, replicated;
#ifndef CKV_URING
  double control_us = 20, ssd_gib_s = 22, h2d_gib_s = 24;
#endif
  bool recreate_blobstore = false;
  int snapshot_core = -1;
  uint32_t snapshot_interval_ms = 5000;
#ifndef CKV_URING
  uint32_t seq_kib = 1024;
#endif
  uint32_t read_qd = 4;
  uint32_t shards() const {
#ifdef CKV_URING
    if (primary_only()) return 1;
#endif
    return replicated ? 1u : ranks;
  }
  // Staging and writer masks still describe the active session.
  uint32_t disk_shards() const {
#ifdef CKV_URING
    if (global_heads() || pages() || single_mla()) return 1;
#endif
    return shards();
  }
  uint64_t extent_count() const { return uint64_t(capacity) * disk_shards(); }
  uint64_t chunk_bytes() const;
  std::string identity() const;
  std::string storage_identity() const;
#ifndef CKV_URING
  static Profile load(const char* path);
#endif
};
#ifdef CKV_URING
// Jobs are dynamic. The largest supported block and smallest aligned
// transfer bound the possible piece count, independently of read QD.
constexpr uint64_t default_chunk_bytes = 1ull << 20;
constexpr uint64_t max_pieces = (1ull << 30) / 4096;
#else
constexpr uint64_t max_pieces = 32;  // SPDK shared read fences.
#endif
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
