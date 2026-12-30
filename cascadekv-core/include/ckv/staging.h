// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/layout.h"
#include "ckv/flight.h"
#include <vector>

namespace ckv {
struct StagingLimits {
  uint64_t alignment, header;
  static uint64_t read_stride(uint64_t bytes) {
    return bytes + ReadFence::index(bytes) * sizeof(ReadFence);
  }
  uint64_t read_span(uint64_t bytes, uint32_t slots) const;
};
// Shared reads either use fixed slots, optionally fall back to private
// buffers, use a bounded replica pool, or map a cross-TP extent on demand.
enum class ReadMode { Fixed, FixedOrPrivate, Pooled, Mapped };

struct StagingPlan {
  ReadMode mode = ReadMode::Fixed;
  // One budget per TP group, including shared buffers.
  uint64_t total = 0, private_bytes = 0, shared_bytes = 0;
  uint32_t writes = 0, read_windows = 0;
  bool explicit_budget = false;
  bool needs_split_plan() const { return !read_windows; }
  static StagingPlan make(const KVLayout&, Config, uint64_t pool_bytes);
  struct SplitPlan {
    uint64_t windows, private_bytes;
  };
  SplitPlan split_plan(const KVLayout&, uint64_t candidates) const;
};

// Directory-side lifetime of shared reads. A mapped extent consumes one
// credit until its last disk pin retires. Other windows have host pins.
class ReadWindows {
 public:
  void init(ReadMode mode, uint32_t count);
  bool acquire(uint64_t& flight, uint64_t serial, bool active,
               KVLayout::Sharing sharing);
  bool release(uint64_t flight);
  bool mapped() const { return mode_ == ReadMode::Mapped; }
  void release_mapping() { ++credits_; }

 private:
  ReadMode mode_ = ReadMode::Fixed;
  uint32_t credits_ = 0;
  std::vector<uint32_t> free_, readers_;
};
uint32_t read_slot(ReadMode mode, uint64_t flight);

// Sparse read mappings use one ready word per 4 KiB position.
inline uint64_t split_span(const KVLayout& cfg) {
  return (StagingLimits::read_stride(cfg.disk_bytes()) + 4095) / 4096 * 4096;
}
}  // namespace ckv
