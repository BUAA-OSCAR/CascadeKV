// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <stdexcept>

namespace ckv {
struct Config;
// Disk extents and the live workers' views need not have the same fanout.
struct KVLayout {
  static constexpr unsigned tokens = 256, element_bytes = 2;
  uint32_t layers = 0, kv_heads = 0, head_dim = 0;
  uint32_t latent_dim = 0, rope_dim = 0;
  uint32_t ranks = 0, capacity = 0;
  uint64_t block_bytes = 0;
  enum class Format { Pages, Mla };
  Format format = Format::Pages;
  bool pages() const { return format == Format::Pages; }
  static bool supported_tp(uint64_t tp) {
    return tp == 1 || tp == 2 || tp == 4 || tp == 8;
  }
  static bool page_tp(uint64_t tp) { return supported_tp(tp); }
  // Shared reference: [stored shards:8 | zero:24 | one-based pool extent:32].
  // MLA stores a full replica and uses writer 0.
  static constexpr unsigned writer_shift = 56;
  static constexpr uint64_t extent_mask = UINT32_MAX;
  static constexpr uint32_t writer_tp(uint64_t ref) {
    return uint32_t(ref >> writer_shift);
  }
  // Return the invalid ID on nonzero reserved bits, never alias a live extent.
  static constexpr uint64_t extent_id(uint64_t ref) {
    const auto id = ref & ((uint64_t{1} << writer_shift) - 1);
    return id <= extent_mask ? id : 0;
  }
  static uint64_t pack_extent(uint64_t writer, uint64_t id) {
    if (!id || id > extent_mask || (writer && !page_tp(writer)))
      throw std::invalid_argument("invalid writer TP or extent ID");
    return (writer << writer_shift) | id;
  }
  uint64_t physical(uint64_t ref) const {
    return pages() ? extent_id(ref) : ref;
  }
  uint64_t tagged(uint64_t id) const {
    return pack_extent(pages() ? shards() : 0, id);
  }
  bool single_mla() const { return format == Format::Mla; }
  uint32_t row_bytes() const {
    return element_bytes *
           (pages() ? kv_heads / shards() * head_dim : latent_dim + rope_dim);
  }
  // Ranks with identical KV bytes form a contiguous group. Only its first
  // rank publishes writes. Every member can claim reads for this shard.
  uint32_t shards() const { return pages() ? std::min(kv_heads, ranks) : 1; }
  uint32_t replicas() const { return ranks / shards(); }
  bool replicated() const { return shards() < ranks; }
  uint32_t shard(uint32_t rank) const { return rank / replicas(); }
  bool writes(uint32_t rank) const { return rank % replicas() == 0; }
  uint64_t writer_mask() const {
    uint64_t mask = 0;
    for (uint32_t r = 0; r < ranks; r += replicas()) mask |= uint64_t{1} << r;
    return mask;
  }
  uint64_t disk_bytes() const { return block_bytes * shards(); }
  uint32_t stored_shards(uint64_t ref) const {
    return pages() ? writer_tp(ref) : 1;
  }
  bool shared_reads() const { return ranks > 1; }
  enum class Sharing { Private, Replica, Split };
  Sharing local_sharing() const {
    return replicated() ? Sharing::Replica : Sharing::Private;
  }
  Sharing sharing(uint64_t ref) const {
    return stored_shards(ref) < shards() ? Sharing::Split : local_sharing();
  }
  bool shared_read(uint64_t ref) const {
    return sharing(ref) != Sharing::Private;
  }
  uint64_t extent_count() const { return capacity; }
  bool valid_writer(uint64_t tp) const {
    if (!pages()) return tp == 1;
    return page_tp(tp) && kv_heads % tp == 0 && (disk_bytes() / tp) % 4096 == 0;
  }
  std::string shape_id() const;
  void resolve_kv(Config);
  void validate_view(bool mla, unsigned layers, unsigned heads, unsigned width,
                     unsigned value_width) const;
};
}  // namespace ckv
