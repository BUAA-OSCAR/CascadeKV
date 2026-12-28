// SPDX-License-Identifier: Apache-2.0
#include "ckv/staging.h"
#include "ckv/flight.h"
#include "storage/config.h"
#include "storage_options.h"

namespace ckv {
namespace {
uint64_t round_up(uint64_t n, uint64_t align) {
  return (n + align - 1) / align * align;
}
}  // namespace

uint64_t StagingLimits::read_stride(uint64_t bytes) const {
  return bytes + (1 + (bytes - 1) / fence_granularity) * sizeof(ReadFence);
}

uint64_t StagingLimits::read_span(uint64_t bytes, uint32_t slots) const {
  return round_up(read_stride(bytes) * slots, alignment);
}

StagingPlan StagingPlan::make(const KVLayout& kv, Config cfg) {
  constexpr auto limits = StorageOptions::staging_limits;
  StagingPlan plan;
  if (cfg.has("staging_gib"))
    plan.total = uint64_t(cfg.number("staging_gib", 1024)) << 30;
  const auto block_bytes = kv.block_bytes;
  const auto stride = block_bytes * kv.shards();
  const auto alignment = limits.alignment;
  plan.writes = stage_count(kv.capacity, block_bytes, kv.shards());
  if (plan.total)
    plan.writes = std::min<uint64_t>(plan.writes,
                                     (plan.total - limits.header) / 2 / stride);
  auto& fixed = plan.shared_bytes;
  fixed = round_up(plan.writes * stride, alignment) + limits.header;
  if (plan.total && (!plan.writes || fixed >= plan.total))
    throw std::invalid_argument(
        "staging_gib too small for shared and private staging");
  if (!StorageOptions::sparse_reads && kv.primary_only()) {
    // Fixed read windows share the budget with private fallback buffers.
    plan.mla_slots = window_count(kv.capacity, block_bytes);
    if (plan.total) {
      const auto minimum = round_up(block_bytes, alignment) * kv.ranks;
      const auto remaining = plan.total - fixed;
      const auto one = limits.read_span(block_bytes, 1);
      if (remaining < minimum + one)
        throw std::invalid_argument(
            "staging_gib too small for shared MLA reads");
      const auto limit =
          std::min(remaining - minimum, std::max(one, remaining / 2));
      plan.mla_slots = std::min<uint64_t>(
          plan.mla_slots,
          limit / alignment * alignment / limits.read_stride(block_bytes));
    }
    fixed += limits.read_span(block_bytes, plan.mla_slots);
  }
  if (StorageOptions::sparse_reads && kv.primary_only()) {
    if (cfg.has("mla_balanced_reads") && !cfg.flag("mla_balanced_reads"))
      throw std::invalid_argument(
          "MLA reads always alternate ranks; remove mla_balanced_reads=false");
    const bool custom = cfg.has("mla_read_pool_mib");
    const uint64_t requested =
        uint64_t(custom ? cfg.number("mla_read_pool_mib", 497664, 0) : 10240)
        << 20;
    const auto limit = std::min(kv.capacity, 65536u);
    if (!plan.total || custom) {
      const auto slots =
          std::min<uint64_t>(kv.capacity, requested / block_bytes);
      if ((requested && !slots) || slots > 65536)
        throw std::invalid_argument(
            "MLA pool requires 1 to 65536 slots; adjust mla_read_pool_mib");
      plan.mla_slots = uint32_t(slots);
      if (plan.total) {
        const auto reads = limits.read_span(block_bytes, plan.mla_slots);
        if (!slots || requested > plan.total - fixed ||
            reads + block_bytes > plan.total - fixed)
          throw std::invalid_argument(
              "mla_read_pool_mib must leave space for flags and rank 0 writes");
        plan.private_bytes =
            (plan.total - fixed - reads) / block_bytes * block_bytes;
      }
    } else {
      // Only the primary needs private write fallback. Round down before
      // filling the remaining space with shared data and aligned fences.
      plan.private_bytes =
          std::max<uint64_t>(1, plan.total / 10 / block_bytes) * block_bytes;
      if (plan.private_bytes >= plan.total - fixed)
        throw std::invalid_argument(
            "staging_gib too small for shared MLA reads");
      const auto remaining = plan.total - fixed - plan.private_bytes;
      const auto per_slot = limits.read_stride(block_bytes);
      plan.mla_slots = std::min<uint64_t>(limit, remaining / per_slot);
      if (!plan.mla_slots ||
          limits.read_span(block_bytes, plan.mla_slots) > remaining)
        throw std::invalid_argument(
            "staging_gib too small for shared MLA reads");
    }
    fixed += limits.read_span(block_bytes, plan.mla_slots);
  } else if (plan.total) {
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
  if (!kv.pages() || !candidates) return {0, private_bytes};
  // Sparse mappings are charged on demand. Fixed windows are preallocated
  // and use eight ticket bits for the window index.
  constexpr bool sparse = StorageOptions::sparse_reads;
  constexpr auto align = StorageOptions::staging_limits.alignment;
  if (sparse && !total) return {0, private_bytes};
  const auto stride =
      sparse ? split_span(kv)
             : kv.disk_bytes() + kv.disk_bytes() / 4096 * sizeof(ReadFence);
  const uint64_t room = total ? total - shared_bytes : 2ull << 30;
  const auto limit = sparse ? candidates : std::min<uint64_t>(256, candidates);
  const auto n = std::min(limit, room / 2 / stride);
  if (!n)
    throw std::invalid_argument("insufficient staging for a shared KV block");
  if (!total) return {n, 0};
  const auto per_rank =
      (room - round_up(n * stride, align)) / kv.ranks / align * align;
  if (per_rank < kv.block_bytes)
    throw std::invalid_argument("insufficient private staging");
  return {n, per_rank / kv.block_bytes * kv.block_bytes};
}
}  // namespace ckv
