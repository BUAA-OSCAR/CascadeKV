// SPDX-License-Identifier: Apache-2.0
#include "ckv/profile.h"
#include "ckv/io.h"
#include <json-c/json.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <stdexcept>

namespace ckv {
namespace {
namespace fs = std::filesystem;

uint32_t default_seq_kib(fs::path path, uint32_t fallback) {
  // Pool creation may follow profile loading. Use the nearest existing parent.
  struct stat st {};
  while (stat(path.c_str(), &st) != 0) {
    if (errno != ENOENT || path == path.root_path()) return fallback;
    path = path.parent_path();
  }
  auto dev = fs::path("/sys/dev/block") /
             (std::to_string(major(st.st_dev)) + ":" +
              std::to_string(minor(st.st_dev)));
  std::error_code ec;
  if (fs::exists(dev / "partition", ec)) dev /= "..";
  auto queue = dev / "queue";
  auto read_limit = [&](const char* name) -> uint64_t {
    uint64_t value = 0;
    std::ifstream in(queue / name);
    return in >> value && value <= UINT32_MAX ? value : 0;
  };
  auto sectors = read_limit("max_sectors_kb");
  auto hw = read_limit("max_hw_sectors_kb");
  auto segments = read_limit("max_segments");
  auto segment_bytes = read_limit("max_segment_size");
  auto page = sysconf(_SC_PAGESIZE);
  auto seq = queue_seq_kib(fallback, sectors, hw, segments, segment_bytes,
                           page > 0 ? page : 4096);
  std::fprintf(stderr, "CascadeKV io_uring dev=%u:%u seq_kib=%u (%s)\n",
               major(st.st_dev), minor(st.st_dev), seq,
               sectors || hw || (segments && segment_bytes) ? "queue" : "fallback");
  return seq;
}
}  // namespace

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
  json_object* budget = nullptr;
  if (json_object_object_get_ex(root.get(), "kbudget_mib", &budget))
    p.kbudget_bytes = uint64_t(integer("kbudget_mib", 0, INT32_MAX)) << 20;
  p.priority = json_object_get_boolean(get("read_priority", json_type_boolean));
  if (json_object_get_boolean(
          json_object_object_get(root.get(), "replicated_mla")))
    throw std::invalid_argument("replicated MLA requires SPDK");
  auto* params = json_object_object_get(root.get(), "chunk_sizing");
  if (params && !json_object_is_type(params, json_type_object))
    throw std::invalid_argument("chunk_sizing");
  if (!params || !json_object_object_get(params, "seq_kib"))
    p.seq_kib = default_seq_kib(p.storage_path, p.seq_kib);
  if (params) {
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
  if (p.kbudget_bytes && p.kbudget_bytes < p.chunk_bytes())
    throw std::invalid_argument("kbudget_mib must fit at least one chunk");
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
  return "uring-v2/" + std::to_string(ranks) + "/" + std::to_string(capacity) +
         "/" + std::to_string(block_bytes) + "/" +
         std::to_string(chunk_bytes()) + "/" + storage_path;
}
std::string Profile::identity() const {
  return storage_identity() + "|" + std::to_string(read_qd) + "/" +
         std::to_string(priority) + "/" + std::to_string(kbudget_bytes);
}
}  // namespace ckv
