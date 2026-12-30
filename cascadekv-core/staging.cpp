// SPDX-License-Identifier: Apache-2.0
#include "ckv/staging.h"
#include "ckv/flight.h"
#include "ckv/config.h"
#include "storage_options.h"

namespace ckv {
namespace {
uint64_t round_up(uint64_t n, uint64_t align) {
  return (n + align - 1) / align * align;
}
}  // namespace

uint64_t StagingLimits::read_span(uint64_t bytes, uint32_t slots) const {
  return round_up(read_stride(bytes) * slots, alignment);
}

StagingPlan StagingPlan::make(const KVLayout& kv, Config cfg,
                              uint64_t requested) {
  constexpr auto limits = StorageOptions::staging_limits;
  StagingPlan plan;
  if (kv.replicated())
    plan.mode = StorageOptions::sparse_reads ? ReadMode::Pooled
                                             : ReadMode::FixedOrPrivate;
  else if (kv.shared_reads() && StorageOptions::sparse_reads)
    plan.mode = ReadMode::Mapped;
  plan.explicit_budget = cfg.has("staging_gib");
  const auto gib =
      plan.explicit_budget ? cfg.number("staging_gib", 1024) : 20u * kv.ranks;
  plan.total = uint64_t(gib) << 30;
  const auto block_bytes = kv.block_bytes;
  const auto stride = kv.disk_bytes();
  const auto alignment = limits.alignment;
  plan.writes = std::min<uint64_t>(window_count(kv.capacity, stride),
                                   (plan.total - limits.header) / 2 / stride);
  auto& fixed = plan.shared_bytes;
  fixed = round_up(plan.writes * stride, alignment) + limits.header;
  if (!plan.writes || fixed >= plan.total)
    throw std::invalid_argument(
        "staging_gib too small for shared and private staging");
  if (plan.mode == ReadMode::FixedOrPrivate) {
    // Fixed read windows share the budget with private fallback buffers.
    plan.read_windows = window_count(kv.capacity, stride);
    const auto minimum = round_up(block_bytes, alignment) * kv.ranks;
    const auto remaining = plan.total - fixed;
    const auto one = limits.read_span(stride, 1);
    if (remaining < minimum + one)
      throw std::invalid_argument("staging_gib too small for shared reads");
    const auto limit =
        std::min(remaining - minimum, std::max(one, remaining / 2));
    plan.read_windows =
        std::min<uint64_t>(plan.read_windows, limit / alignment * alignment /
                                                  limits.read_stride(stride));
    fixed += limits.read_span(stride, plan.read_windows);
  }
  if (plan.mode == ReadMode::Pooled) {
    if (requested) {
      const auto slots = std::min<uint64_t>(kv.capacity, requested / stride);
      if (!slots || slots > 65536)
        throw std::invalid_argument(
            "shared read pool requires 1 to 65536 slots");
      plan.read_windows = uint32_t(slots);
      const auto reads = limits.read_span(stride, plan.read_windows);
      if (requested > plan.total - fixed || reads + stride > plan.total - fixed)
        throw std::invalid_argument(
            "shared read pool must leave space for flags and writes");
      plan.private_bytes = (plan.total - fixed - reads) / stride * block_bytes;
    } else {
      // Only one writer per physical shard needs private fallback. Round down before
      // filling the remaining space with shared data and aligned fences.
      plan.private_bytes =
          std::max<uint64_t>(1, plan.total / 10 / stride) * block_bytes;
      const auto private_total = plan.private_bytes * kv.shards();
      if (private_total >= plan.total - fixed)
        throw std::invalid_argument("staging_gib too small for shared reads");
      const auto remaining = plan.total - fixed - private_total;
      const auto limit = std::min(kv.capacity, 65536u);
      const auto per_slot = limits.read_stride(stride);
      plan.read_windows = std::min<uint64_t>(limit, remaining / per_slot);
      if (!plan.read_windows ||
          limits.read_span(stride, plan.read_windows) > remaining)
        throw std::invalid_argument("staging_gib too small for shared reads");
    }
    fixed += limits.read_span(stride, plan.read_windows);
  } else {
    // Allow the allocator to round each mapping to its minimum page size.
    const auto available =
        (plan.total - fixed) / kv.ranks / alignment * alignment;
    plan.private_bytes = available / block_bytes * block_bytes;
    if (!plan.private_bytes)
      throw std::invalid_argument(
          "staging_gib must leave one private KV block per rank");
  }
  return plan;
}

StagingPlan::SplitPlan StagingPlan::split_plan(const KVLayout& kv,
                                               uint64_t candidates) const {
  if (!needs_split_plan() || !candidates) return {0, private_bytes};
  // Sparse mappings are charged on demand. Fixed windows are preallocated
  // and use eight ticket bits for the window index.
  const bool sparse = mode == ReadMode::Mapped;
  constexpr auto align = StorageOptions::staging_limits.alignment;
  const auto stride =
      sparse ? split_span(kv) : StagingLimits::read_stride(kv.disk_bytes());
  const uint64_t room = total - shared_bytes;
  const auto limit = sparse ? candidates : std::min<uint64_t>(256, candidates);
  const auto n = std::min(limit, room / 2 / stride);
  if (!n)
    throw std::invalid_argument("insufficient staging for a shared KV block");
  const auto per_rank =
      (room - round_up(n * stride, align)) / kv.ranks / align * align;
  if (per_rank < kv.block_bytes)
    throw std::invalid_argument("insufficient private staging");
  return {n, per_rank / kv.block_bytes * kv.block_bytes};
}

uint32_t read_slot(ReadMode mode, uint64_t flight) {
  return mode == ReadMode::Pooled ? pool_slot(flight) : window_index(flight);
}

void ReadWindows::init(ReadMode mode, uint32_t count) {
  mode_ = mode;
  if (mapped()) {
    credits_ = count;
    return;
  }
  readers_.resize(count);
  free_.reserve(count);
  for (uint32_t i = 0; i < count; ++i) free_.push_back(i);
}

bool ReadWindows::acquire(uint64_t& flight, uint64_t serial, bool active,
                          KVLayout::Sharing sharing) {
  if (sharing == KVLayout::Sharing::Private) return true;
  if (mapped()) {
    if (active) return true;
    if (!credits_) return false;
    --credits_;
    return true;
  }
  if (!flight) {
    // Do not change the source of an outstanding private read.
    // A wider source shard never fits in one private destination slot.
    if (active || free_.empty())
      return mode_ == ReadMode::FixedOrPrivate &&
             sharing == KVLayout::Sharing::Replica;
    if (mode_ == ReadMode::Pooled) {
      if (serial >= (1ull << 46))
        throw std::runtime_error("shared lease generation exhausted");
      flight = (serial << 16) | free_.back();
    } else {
      flight = flight_id(serial, free_.back());
    }
    free_.pop_back();
  }
  ++readers_[read_slot(mode_, flight)];
  return true;
}

bool ReadWindows::release(uint64_t flight) {
  auto slot = read_slot(mode_, flight);
  if (--readers_[slot]) return false;
  free_.push_back(slot);
  return true;
}
}  // namespace ckv
