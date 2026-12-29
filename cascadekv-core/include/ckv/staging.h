// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/layout.h"

namespace ckv {
struct StagingLimits {
  uint64_t alignment, header, fence_granularity;
  uint64_t read_stride(uint64_t bytes) const;
  uint64_t read_span(uint64_t bytes, uint32_t slots) const;
};
struct StagingPlan {
  // One budget per TP group, including shared buffers.
  uint64_t total = 0, private_bytes = 0, shared_bytes = 0;
  uint32_t writes = 0, mla_slots = 0;
  bool explicit_budget = false;
  static StagingPlan make(const KVLayout&, Config);
  struct SplitPlan {
    uint64_t windows, private_bytes;
  };
  SplitPlan split_plan(const KVLayout&, uint64_t candidates) const;
};

// Sparse read mappings use one ready word per 4 KiB position.
inline uint64_t split_span(const KVLayout& cfg) {
  const auto bytes = cfg.disk_bytes();
  const auto flags = bytes / 4096 * sizeof(uint32_t);
  return bytes + ((flags + 4095) / 4096) * 4096;
}
}  // namespace ckv
