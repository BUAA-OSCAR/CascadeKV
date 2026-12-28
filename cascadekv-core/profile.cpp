// SPDX-License-Identifier: Apache-2.0
#include "ckv/profile.h"
#include "storage/calibration.h"
#include <filesystem>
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

// ckv-meta starts before vLLM. Check the model when available, otherwise
// accept only the unique block geometries supported by the CUDA paths.
// The connector and worker independently check the live KV tensors.
void Profile::resolve_kv(Config cfg) {
  const auto tp = ranks = cfg.number("ranks", 64);
  const uint64_t bytes = cfg.has("block_bytes") ? cfg.number("block_bytes", 1ll << 30) : 0;
  if (bytes % 4096)
    throw std::invalid_argument("block_bytes must be a multiple of 4096");
  if (!bytes && !cfg.has("model_config"))
    throw std::invalid_argument("provide model_config or use a matching model template");
  constexpr uint64_t page_bytes = 256ull * 48 * 2 * 8 * 128 * 2;
  constexpr uint64_t mla_bytes = 256ull * 27 * (512 + 64) * 2;
  bool page = Profile::page_tp(tp) && (!bytes || bytes * tp == page_bytes);
  bool mla = (tp == 1 || tp == 2) && (!bytes || bytes == mla_bytes);
  if (cfg.has("model_config")) {
    const std::filesystem::path path(cfg.text("model_config"));
    if (!path.is_absolute())
      throw std::invalid_argument("model_config must be an absolute path to config.json");
    Json root(json_object_from_file(path.c_str()), json_object_put);
    if (!root || !json_object_is_type(root.get(), json_type_object))
      throw std::invalid_argument("cannot read model_config: " + path.string());
    Config model{root.get()};
    if (model.has("text_config")) model = {model.field("text_config", json_type_object)};
    auto layers = model.number("num_hidden_layers", 65536);
    if (model.has("kv_lora_rank")) {
      page = false;
      mla = mla && layers == 27 && model.number("kv_lora_rank", 65536) == 512 &&
            model.number("qk_rope_head_dim", 65536) == 64;
    } else {
      mla = false;
      auto heads = model.number("num_attention_heads", 65536);
      const bool width = model.has("head_dim")
          ? model.number("head_dim", 65536) == 128
          : model.number("hidden_size", 1 << 24) == 128 * heads;
      page = page && layers == 48 && width && heads % tp == 0 &&
             model.number("num_key_value_heads", 65536) == 8;
    }
  }
  format = page ? Format::Pages : mla ? Format::Mla : Format::Other;
  if (format == Format::Other && cfg.has("model_config"))
    throw std::invalid_argument("unsupported or mismatched KV structure, ranks or block_bytes");
  block_bytes = bytes ? bytes : (page ? page_bytes / tp : mla_bytes);
}

Profile Profile::load(const char* path, bool fresh) {
  Json json(json_object_from_file(path), json_object_put);
  if (!json) throw std::invalid_argument("cannot open storage profile");
  return from_config({json.get()}, path, fresh);
}

Profile Profile::from_config(Config cfg, const char* path, bool fresh) {
  Profile p{};
  if (cfg.has("staging_gib"))
    p.staging_total = uint64_t(cfg.number("staging_gib", 1024)) << 30;
  p.resolve_kv(cfg);
  if (cfg.has("kbudget_mib"))
    p.kbudget_bytes = uint64_t(cfg.number("kbudget_mib", INT32_MAX, 0)) << 20;
  if (cfg.has("mla_batch_dma")) p.mla_batch_dma = cfg.flag("mla_batch_dma");
  if (cfg.has("mla_restore_high_priority"))
    p.mla_restore_high_priority = cfg.flag("mla_restore_high_priority");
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
  const auto chunk = p.chunk_bytes();
  if (p.kbudget_bytes && p.kbudget_bytes < chunk)
    throw std::invalid_argument("kbudget_mib must fit at least one chunk");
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
