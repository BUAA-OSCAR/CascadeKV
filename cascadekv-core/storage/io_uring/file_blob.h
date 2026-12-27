// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/profile.h"
#include "ckv/flight.h"
#include <unistd.h>
#include <string>
#include <system_error>

namespace ckv::file {
inline void check(int rc, const std::string& context) {
  if (rc < 0) throw std::system_error(errno, std::generic_category(), context);
}
struct Fd {
  int fd = -1;
  Fd() = default;
  Fd(int raw, const std::string& context) : fd(raw) { check(fd, context); }
  Fd(const Fd&) = delete;
  Fd(Fd&& o) noexcept : fd(o.fd) { o.fd = -1; }
  ~Fd() {
    if (fd >= 0) close(fd);
  }
  operator int() const { return fd; }
};
struct Address {
  uint64_t file, offset;
};
constexpr uint64_t target_blob_size = 1ull << 30;
inline uint64_t blocks_per_blob(uint64_t stride) {
  // Round the number of complete KV blocks to the nearest integer, ties up.
  // Profile::load guarantees 0 < stride <= 1 GiB.
  return (target_blob_size + stride / 2) / stride;
}
inline Address locate(uint64_t id, uint64_t stride) {
  auto count = blocks_per_blob(stride);
  return {(id - 1) / count, (id - 1) % count * stride};
}
inline uint64_t stage_bytes(const Profile& cfg) {
  return cfg.write_slots() * cfg.slot_bytes() * cfg.shards();
}
// Sparse tmpfs tail. Only live shared reads allocate pages. One ready word
// per possible 4 KiB starting position, independent of the chosen chunk.
inline uint64_t split_span(const Profile& cfg) {
  const auto bytes = cfg.disk_bytes();
  const auto flags = bytes / 4096 * sizeof(uint32_t);
  return bytes + ((flags + 4095) / 4096) * 4096;
}
// Keep the data contiguous for a single CUDA host registration. Reserve
// fence space for any aligned chunk size, even before auto-calibration.
inline uint64_t mla_span(const Profile& cfg) {
  auto flags = cfg.mla_bytes() / 4096 * sizeof(ReadFence);
  return cfg.mla_bytes() + ((flags + 4095) / 4096) * 4096;
}
inline uint64_t split_offset(const Profile& cfg, uint64_t index) {
  return stage_bytes(cfg) + 4096 + mla_span(cfg) + index * split_span(cfg);
}
// Only restored blocks with a smaller writer TP need a split window.
// Reserve up to half the post-write budget for simultaneous splits. New
// writes use the current TP and never add to that set during this session.
struct SplitPlan {
  uint64_t windows, private_bytes;
};
inline SplitPlan split_plan(const Profile& cfg, uint64_t candidates) {
  if (!cfg.pages() || !cfg.staging_total || !candidates)
    return {0, cfg.private_staging};
  const auto room = cfg.staging_total - split_offset(cfg, 0);
  const auto n = std::min(candidates, room / 2 / split_span(cfg));
  const auto remaining = room - n * split_span(cfg);
  return {n, remaining / cfg.ranks / cfg.block_bytes * cfg.block_bytes};
}
std::string geometry(const Profile&);
struct Pool {
  Fd root, data;
  std::vector<Fd> files;
  std::string stage_name;
  Fd stage;
  bool fresh = false, created_stage = false;
  Pool(const Profile&, const std::string& name, bool owner);
  ~Pool();
};
}  // namespace ckv::file
