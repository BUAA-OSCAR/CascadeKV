// SPDX-License-Identifier: Apache-2.0
#include "ckv/profile.h"
#include "storage/calibration.h"
#include <set>

namespace ckv {
json_object* Config::field(const char* key, json_type type) const {
  json_object* value;
  if (!json_object_object_get_ex(obj, key, &value) ||
      !json_object_is_type(value, type))
    throw std::invalid_argument(std::string("invalid field ") + key);
  return value;
}

int64_t Config::number(const char* key, int64_t max, int64_t min) const {
  auto n = json_object_get_int64(field(key, json_type_int));
  if (n < min || n > max) throw std::invalid_argument(key);
  return n;
}

ChunkSizingInputs Config::sizing(uint64_t members, uint64_t stripe_kib) const {
  auto positive = [&](const char* key) {
    json_object* v;
    if (!json_object_object_get_ex(obj, key, &v) ||
        (!json_object_is_type(v, json_type_double) &&
         !json_object_is_type(v, json_type_int)))
      throw std::invalid_argument(key);
    auto n = json_object_get_double(v);
    if (!(n > 0 && n <= 1e6)) throw std::invalid_argument(key);
    return n;
  };
  auto kib = [&](const char* key) {
    auto n = positive(key);
    if (std::floor(n) != n) throw std::invalid_argument(key);
    return uint64_t(n);
  };
  return {positive("ssd_gib_s"),
          positive("h2d_gib_s"),
          positive("control_us"),
          kib(has("dseq_kib") ? "dseq_kib" : "seq_kib"),
          members,
          stripe_kib,
          has("dseq_max_kib") ? kib("dseq_max_kib") : 0};
}

Profile Profile::load(const char* path, bool fresh) {
  Json json(json_object_from_file(path), json_object_put);
  if (!json) throw std::invalid_argument("cannot open storage profile");
  return from_config({json.get()}, path, fresh);
}

Profile Profile::from_config(Config cfg, const char* path, bool fresh) {
  Profile p{};
  p.ranks = cfg.number("ranks", 64);
  p.capacity = cfg.number("capacity", INT32_MAX);
  p.block_bytes = cfg.number("block_bytes", 1ll << 30);
  if (p.block_bytes % 4096)
    throw std::invalid_argument("block_bytes must be a multiple of 4096");
  if (cfg.has("read_qd")) p.read_qd = cfg.number("read_qd", max_qd);
  p.priority = cfg.flag("read_priority");
  p.replicated = cfg.has("replicated_mla") && cfg.flag("replicated_mla");
  if (cfg.has("index_path"))
    throw std::invalid_argument("index_path is unsupported");
  if (cfg.has("create_blobstore"))
    throw std::invalid_argument("create_blobstore is a one-time CLI option");
  if (cfg.has("recreate_blobstore") && cfg.flag("recreate_blobstore"))
    throw std::invalid_argument(
        "recreate_blobstore is unsafe in a persistent profile");
  p.snapshot_core = cfg.number("snapshot_core", 1023, 0);
  if (cfg.has("snapshot_interval_ms"))
    p.snapshot_interval_ms = cfg.number("snapshot_interval_ms", INT32_MAX);
  auto* cores = cfg.field("cores", json_type_array);
  if (json_object_array_length(cores) != p.ranks)
    throw std::invalid_argument("one core per rank required");
  std::set<int> cpus{p.snapshot_core};
  for (unsigned i = 0; i < p.ranks; ++i) {
    auto* obj = json_object_array_get_idx(cores, i);
    auto core = json_object_get_int64(obj);
    if (!json_object_is_type(obj, json_type_int) || core < 0 || core >= 1024 ||
        !cpus.insert(core).second)
      throw std::invalid_argument("invalid or overlapping CPU core");
    p.cores.push_back(core);
  }
  p.load_storage(cfg, path, fresh);
  p.chunk_bytes();
  return p;
}

uint64_t Profile::chunk_bytes() const {
  if (!sizing.ssd_count) return std::min<uint64_t>(block_bytes, 1u << 20);
  return select_chunk_size(block_bytes, sizing).bytes;
}

uint64_t Profile::calibration_limit() const {
  return calibration::transfer_limit(block_bytes, read_qd);
}

}  // namespace ckv
