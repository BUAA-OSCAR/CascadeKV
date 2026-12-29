// SPDX-License-Identifier: Apache-2.0
#include "ckv/profile.h"
#include "storage/config.h"
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <set>
#include <string_view>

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

// The budget covers KV payload across all ranks, excluding filesystem or
// Blobstore metadata. Keep the resolved block count as the on-disk identity.
uint32_t Config::capacity_blocks(uint64_t logical_bytes) const {
  if (has("capacity") == has("capacity_gib"))
    throw std::invalid_argument("set exactly one of capacity or capacity_gib");
  if (has("capacity")) return number("capacity", INT32_MAX);
  const uint64_t gib = number("capacity_gib", UINT64_MAX >> 30);
  const uint64_t blocks = (gib << 30) / logical_bytes;
  if (blocks == 0 || blocks > INT32_MAX)
    throw std::invalid_argument("capacity_gib must fit 1 to 2147483647 logical KV blocks");
  return static_cast<uint32_t>(blocks);
}

ChunkSizingInputs Config::sizing() const {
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
          kib("dseq_kib"),
          has("ssd_count") ? kib("ssd_count") : 1,
          has("stripe_kib") ? kib("stripe_kib") : kib("dseq_kib"),
          has("dseq_max_kib") ? kib("dseq_max_kib") : 0};
}

Profile Profile::load(const char* path) {
  Json json(json_object_from_file(path), json_object_put);
  if (!json) throw std::invalid_argument("cannot open storage profile");
  auto profile = from_config({json.get()}, path);
  // A directory has one optional measurement file. Never probe hardware,
  // modify the file or compare it against the current session.
  const auto file = std::filesystem::path(path).parent_path() / "calibration.json";
  if (!std::filesystem::exists(file)) return profile;
  try {
    if (!std::filesystem::is_regular_file(file) || std::filesystem::file_size(file) > 8192)
      throw std::invalid_argument("expected a small regular file");
    std::ifstream input(file);
    std::string data(std::istreambuf_iterator<char>{input}, {});
    if (!input || data.empty()) throw std::invalid_argument("empty or unreadable file");
    std::unique_ptr<json_tokener, decltype(&json_tokener_free)> parser(
        json_tokener_new(), json_tokener_free);
    if (!parser) throw std::bad_alloc();
    json_tokener_set_flags(parser.get(), JSON_TOKENER_STRICT);
    Json record(json_tokener_parse_ex(parser.get(), data.data(), data.size()), json_object_put);
    if (!record || !json_object_is_type(record.get(), json_type_object))
      throw std::invalid_argument("expected a JSON object");
    profile.sizing = Config{record.get()}.sizing();
    profile.chunk_bytes();  // Validate the measured range and alignment.
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(file.string() + ": " + e.what());
  }
  return profile;
}

Profile Profile::from_config(Config cfg, const char* path) {
  Profile p{};
  p.resolve_kv(cfg);
  if (cfg.has("mla_batch_dma")) p.mla_batch_dma = cfg.flag("mla_batch_dma");
  if (cfg.has("mla_restore_high_priority"))
    p.mla_restore_high_priority = cfg.flag("mla_restore_high_priority");
  if (cfg.has("read_qd")) p.read_qd = cfg.number("read_qd", max_qd);
  p.priority = cfg.flag("read_priority");
  if (cfg.has("index_path"))
    throw std::invalid_argument("index_path is unsupported");
  if (cfg.has("create_blobstore"))
    throw std::invalid_argument("create_blobstore is a one-time CLI option");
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
  p.load_storage(cfg, path);
  p.staging = StagingPlan::make(p, cfg);
  return p;
}

std::string Profile::identity() const {
  return storage_identity(true) + "|session/" + std::to_string(ranks) + "/" +
         std::to_string(read_qd) + "/" + std::to_string(chunk_bytes()) + "/" +
         std::to_string(priority) + "/" + std::to_string(staging.total) + "/" +
         std::to_string(staging.private_bytes) + "/" +
         std::to_string(staging.mla_slots) + "/" +
         std::to_string(mla_restore_high_priority) + "/" +
         std::to_string(mla_batch_dma) + session_suffix();
}

uint64_t Profile::chunk_bytes() const {
  if (!sizing.ssd_count) return std::min<uint64_t>(block_bytes, 1u << 20);
  return select_chunk_size(block_bytes, sizing).bytes;
}

Profile Profile::service(int argc, char** argv) {
  if (argc > 1 && std::string_view(argv[1]) == "--create-blobstore")
    throw std::invalid_argument(
        "expected an existing pool. Use ckv-mkfs and ckv-pool offline.");
  if (argc != 3 || argv[1][0] == '-')
    throw std::invalid_argument("usage: ckv-meta io.json /absolute/path/to/socket");
  auto cfg = load(argv[1]);
  std::fprintf(stderr, "CascadeKV chunk source=%s chunk_bytes=%lu\n",
               cfg.sizing.ssd_count ? "calibration.json" : "default", cfg.chunk_bytes());
  return cfg;
}

}  // namespace ckv
