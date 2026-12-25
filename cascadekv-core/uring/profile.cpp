// SPDX-License-Identifier: Apache-2.0
#include "ckv/profile.h"
#include "ckv/io.h"
#include <json-c/json.h>
#include <cmath>
#include <filesystem>
#include <memory>
#include <set>
#include <stdexcept>

namespace ckv {
Profile Profile::load(const char* path) {
  std::unique_ptr<json_object, decltype(&json_object_put)> root(
      json_object_from_file(path), json_object_put);
  if (!root) throw std::invalid_argument("cannot open io_uring profile");
  auto get = [&](const char* field, json_type type) {
    auto* v = json_object_object_get(root.get(), field);
    if (!v || !json_object_is_type(v, type))
      throw std::invalid_argument(std::string("invalid field ") + field);
    return v;
  };
  auto integer = [&](const char* field, int min, int max, int fallback = -1) {
    if (fallback >= 0 && !json_object_object_get(root.get(), field))
      return fallback;
    auto n = json_object_get_int64(get(field, json_type_int));
    if (n < min || n > max) throw std::invalid_argument(field);
    return int(n);
  };
  if (std::string(json_object_get_string(get("backend", json_type_string))) !=
      "io_uring")
    throw std::invalid_argument("expected io_uring backend");
  Profile p{};
  p.storage_path =
      json_object_get_string(get("storage_path", json_type_string));
  if (!std::filesystem::path(p.storage_path).is_absolute() ||
      p.storage_path == "/")
    throw std::invalid_argument("expected an absolute, dedicated storage_path");
  p.block_bytes = integer("block_bytes", 4096, 1 << 30);
  p.capacity = integer("capacity", 1, INT32_MAX);
  p.ranks = integer("ranks", 1, 64);
  p.snapshot_core = integer("snapshot_core", 0, 1023);
  p.snapshot_interval_ms = integer("snapshot_interval_ms", 1, INT32_MAX, 5000);
  p.read_qd = integer("read_qd", 1, 128, 32);
  p.priority = json_object_get_boolean(get("read_priority", json_type_boolean));
  p.seq_kib = 512;
  if (json_object_get_boolean(
          json_object_object_get(root.get(), "replicated_mla")))
    throw std::invalid_argument("replicated MLA requires SPDK");
  if (auto* params = json_object_object_get(root.get(), "chunk_sizing")) {
    auto number = [&](const char* name, double def) {
      auto* v = json_object_object_get(params, name);
      if (!v) return def;
      auto n = json_object_get_double(v);
      if ((!json_object_is_type(v, json_type_double) &&
           !json_object_is_type(v, json_type_int)) ||
          !(n > 0 && n <= 1e6))
        throw std::invalid_argument(name);
      return n;
    };
    if (!json_object_is_type(params, json_type_object))
      throw std::invalid_argument("chunk_sizing");
    p.control_us = number("control_us", p.control_us);
    p.ssd_gib_s = number("ssd_gib_s", p.ssd_gib_s);
    p.h2d_gib_s = number("h2d_gib_s", p.h2d_gib_s);
    double seq = number("seq_kib", p.seq_kib);
    if (seq != std::floor(seq)) throw std::invalid_argument("seq_kib");
    p.seq_kib = uint32_t(seq);
  }
  auto* cpus = get("cores", json_type_array);
  std::set<int> seen{p.snapshot_core};
  if (json_object_array_length(cpus) != p.ranks)
    throw std::invalid_argument("one CPU per rank required");
  for (unsigned i = 0; i < p.ranks; ++i) {
    auto* cpu = json_object_array_get_idx(cpus, i);
    auto id = json_object_get_int64(cpu);
    if (!json_object_is_type(cpu, json_type_int) || id < 0 || id > 1023 ||
        !seen.insert(id).second)
      throw std::invalid_argument("invalid CPU");
    p.cores.push_back(id);
  }
  if (p.block_bytes % 4096 || p.slot_bytes() > (1ull << 30) ||
      p.slot_bytes() * p.ranks > (1ull << 30) ||
      p.extent_count() > UINT64_MAX / p.slot_bytes())
    throw std::invalid_argument("invalid io_uring geometry");
  return p;
}

uint64_t Profile::chunk_bytes() const {
  auto fastest = std::max(ssd_gib_s, h2d_gib_s) * (1ull << 30);
  auto optimum =
      uint64_t(std::ceil(std::sqrt(block_bytes * control_us * 1e-6 * fastest)));
  uint64_t seq = uint64_t(seq_kib) << 10;
  auto target = std::max<uint64_t>(
      {4096, seq, (std::max(optimum, seq) + read_qd - 1) / read_qd,
       (block_bytes + max_pieces - 1) / max_pieces});
  uint64_t size = 4096;
  while (size < target) size *= 2;
  return size;
}
std::string Profile::storage_identity() const {
  return "uring-v1/" + std::to_string(ranks) + "/" + std::to_string(capacity) +
         "/" + std::to_string(block_bytes) + "/" +
         std::to_string(chunk_bytes()) + "/" + storage_path;
}
std::string Profile::identity() const {
  return storage_identity() + "|" + std::to_string(read_qd) + "/" +
         std::to_string(priority);
}
}  // namespace ckv
