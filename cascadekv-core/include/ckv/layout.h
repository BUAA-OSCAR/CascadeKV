// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <string>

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
  uint64_t physical(uint64_t ref) const {
    return pages() ? uint32_t(ref) : ref;
  }
  // Only pages need the writer TP in the high word. MLA extents are
  // complete at every TP and retain the same ID across restarts.
  uint64_t tagged(uint64_t id) const {
    return pages() ? (uint64_t(ranks) << 32) | id : id;
  }
  bool single_mla() const { return format == Format::Mla; }
  uint32_t row_bytes() const {
    return element_bytes *
           (pages() ? kv_heads / ranks * head_dim : latent_dim + rope_dim);
  }
  uint64_t disk_bytes() const {
    return pages() ? block_bytes * ranks : block_bytes;
  }
  bool primary_only() const { return single_mla() && ranks > 1; }
  bool shared_reads() const { return ranks > 1; }
  bool shared_read(uint64_t ref) const {
    return shared_reads() &&
           (single_mla() || (page_tp(ref >> 32) && (ref >> 32) < ranks));
  }
  uint32_t shards() const { return primary_only() ? 1u : ranks; }
  uint64_t extent_count() const { return capacity; }
  bool valid_writer(uint64_t tp) const {
    return page_tp(tp) && kv_heads % tp == 0 && (disk_bytes() / tp) % 4096 == 0;
  }
  std::string shape_id() const;
  void resolve_kv(Config);
  void validate_view(bool mla, unsigned layers, unsigned heads, unsigned width,
                     unsigned value_width) const;
};
}  // namespace ckv
