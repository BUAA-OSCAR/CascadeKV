// SPDX-License-Identifier: Apache-2.0
#include "ckv/profile.h"
#include "../config.h"
#include "ckv/io.h"
#include "file_blob.h"
#include <fcntl.h>
#include <cstdio>
#include <sys/stat.h>
#include <filesystem>
#include <string_view>

namespace ckv {
namespace {
ChunkSizingInputs measurements(Config cfg) {
  Config params{cfg.field("chunk_sizing", json_type_object)};
  if (params.has("seq_kib"))
    throw std::invalid_argument("use dseq_kib instead of seq_kib");
  if (params.has("method") && std::string_view(params.text("method")) != "paper")
    throw std::invalid_argument("unsupported chunk_sizing method");
  return params.sizing(params.number("ssd_count", 65536),
                       params.number("stripe_kib", 1 << 20));
}
}  // namespace

// Cache measurements only. Chunk boundaries are a runtime scheduling choice.
std::string Profile::validate_probe(int fd) const {
  Json obj(json_object_from_fd(fd), json_object_put);
  Config result{obj.get()};
  if (!obj) throw std::runtime_error("invalid calibration output");
  Profile probe{};
  probe.resolve_kv(result);
  if (storage_path != result.text("storage_path") ||
      probe.block_bytes != block_bytes || probe.format != format)
    throw std::runtime_error("I/O profile changed during calibration");
  if (probe.ranks != ranks ||
      (result.has("read_qd") ? result.number("read_qd", max_qd) : default_qd) != read_qd)
    throw std::runtime_error("rank count or queue depth changed during calibration");
  auto bytes = select_chunk_size(block_bytes, measurements(result)).bytes;
  if (kbudget_bytes && kbudget_bytes < bytes)
    throw std::runtime_error("insufficient kbudget_mib");
  Json record(json_object_new_object(), json_object_put);
  json_object_object_add(
      record.get(), "chunk_sizing",
      json_object_get(result.field("chunk_sizing", json_type_object)));
  json_object_object_add(record.get(), "block_bytes",
                         json_object_new_int64(block_bytes));
  json_object_object_add(record.get(), "ranks",
                         json_object_new_int64(ranks));
  json_object_object_add(record.get(), "read_qd",
                         json_object_new_int64(read_qd));
  json_object_object_add(record.get(), "probe_core", json_object_new_int64(cores.at(0)));
  json_object_object_add(record.get(), "chunk_bytes", json_object_new_int64(bytes));
  return json_object_to_json_string_ext(record.get(), JSON_C_TO_STRING_PRETTY);
}

void Profile::load_storage(Config cfg, const char*, bool) {
  if (std::string_view(cfg.text("backend")) != "io_uring")
    throw std::invalid_argument("expected io_uring backend");
  storage_path = cfg.text("storage_path");
  if (!std::filesystem::path(storage_path).is_absolute() ||
      std::filesystem::path(storage_path).lexically_normal() == "/")
    throw std::invalid_argument("expected an absolute, dedicated storage_path");
  if (replicated) throw std::invalid_argument("replicated MLA requires SPDK");
  if (cfg.has("storage_layout"))
    throw std::invalid_argument("remove storage_layout; io_uring selects the layout from KV geometry");
  if (format == Format::Other)
    throw std::invalid_argument("unsupported or mismatched KV structure, ranks or block_bytes");
  capacity = cfg.capacity_blocks(disk_bytes());
  if (block_bytes * ranks > (1ull << 30) ||
      extent_count() > UINT64_MAX / disk_bytes())
    throw std::invalid_argument("invalid io_uring geometry");
  // This page identifies the shared memory owner. Count it exactly once.
  const auto fixed = file::stage_bytes(*this) + 4096;
  if (staging_total && (!write_slots() || fixed >= staging_total))
    throw std::invalid_argument("staging_gib too small for shared and private staging");
  if (primary_only()) {
    if (cfg.has("mla_balanced_reads") &&
        !cfg.flag("mla_balanced_reads"))
      throw std::invalid_argument("MLA reads always alternate ranks; remove mla_balanced_reads=false");
    const bool custom = cfg.has("mla_read_pool_mib");
    const uint64_t requested = uint64_t(custom ? cfg.number("mla_read_pool_mib", 497664, 0) : 10240) << 20;
    const auto limit = std::min(capacity, 65536u);
    if (!staging_total || custom) {
      const auto slots = std::min<uint64_t>(capacity, requested / block_bytes);
      if ((requested && !slots) || slots > 65536)
        throw std::invalid_argument("MLA pool requires 1 to 65536 slots; adjust mla_read_pool_mib");
      mla_slots = uint32_t(slots);
      if (staging_total) {
        if (!slots || requested > staging_total - fixed ||
            file::mla_span(*this) + block_bytes > staging_total - fixed)
          throw std::invalid_argument("mla_read_pool_mib must leave space for flags and rank 0 writes");
        private_staging = (staging_total - fixed - file::mla_span(*this)) /
                            block_bytes * block_bytes;
      }
    } else {
      // Only the primary needs private write fallback. Round down before
      // filling the remaining space with shared data and aligned fences.
      private_staging = std::max<uint64_t>(1, staging_total / 10 / block_bytes)
                          * block_bytes;
      const auto remaining = staging_total - fixed - private_staging;
      const auto per_slot = block_bytes + block_bytes / 4096 * sizeof(ReadFence);
      mla_slots = std::min<uint64_t>(limit, remaining / per_slot);
      if (!mla_slots || file::mla_span(*this) > remaining)
        throw std::invalid_argument("staging_gib too small for shared MLA reads");
    }
  } else if (staging_total) {
    private_staging = (staging_total - fixed) / ranks / block_bytes * block_bytes;
    if (!private_staging)
      throw std::invalid_argument("staging_gib must leave one private KV block per rank");
  }
  if (cfg.has("auto_calibrate")) auto_calibrate = cfg.flag("auto_calibrate");
  // An explicit offline profile can retune an existing pool without rewriting it.
  try {
    if (cfg.has("chunk_sizing")) {
      Config params{cfg.field("chunk_sizing", json_type_object)};
      if (params.has("method") && std::string_view(params.text("method")) != "paper")
        throw std::invalid_argument("unsupported chunk_sizing method");
      if (json_object_object_length(params.obj) > int(params.has("method"))) {
        sizing = measurements(cfg);
        chunk_bytes();
      }
    }
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(std::string(e.what()) +
      "\nRemove incomplete chunk_sizing to auto-calibrate a new CUDA pool."
      "\nTo calibrate offline, run ckv-calibrate io.json > io.calibrated.json"
      "\nFor the 1 MiB fallback, omit chunk_sizing and set auto_calibrate to false.");
  }
  if (!sizing.ssd_count) load_pool_calibration();
}

std::string Profile::calibration_name() const {
  // Bound the filename even for 64 workers. Only the owner CPU probes.
  std::string placement = std::to_string(cores.at(0)) + "-";
  return "calibration-" + placement + std::to_string(ranks) + "-" +
         std::to_string(block_bytes) + "-" + std::to_string(read_qd) + ".json";
}

void Profile::load_pool_calibration() {
  const auto cache = storage_path + "/" + calibration_name();
  file::Fd saved;
  saved.fd =
      open(cache.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
  if (saved.fd < 0) {
    if (errno != ENOENT) file::check(-1, "open pool calibration");
    return;
  }
  struct stat st{};
  file::check(fstat(saved, &st), "stat pool calibration");
  if (!S_ISREG(st.st_mode) || st.st_uid != geteuid() || st.st_nlink != 1 ||
      st.st_size <= 0 || st.st_size > 8192)
    throw std::runtime_error("invalid pool calibration file");
  Json record(json_object_from_fd(saved), json_object_put);
  Config params{record.get()};
  if (!record ||
      uint64_t(params.number("block_bytes", 1ll << 30)) != block_bytes ||
      params.number("ranks", 64) != ranks)
    throw std::runtime_error("pool calibration geometry mismatch");
  if (params.number("probe_core", 1023, 0) != cores.at(0) ||
      params.number("read_qd", max_qd) != read_qd)
    throw std::runtime_error("pool calibration placement mismatch");
  sizing = measurements(params);
  calibrated_pool = true;
}

Profile Profile::service(int argc, char** argv) {
  const bool probe =
      argc == 4 && std::string_view(argv[1]) == "--auto-calibrate";
  if (argc != 3 && !probe)
    throw std::invalid_argument(
        "usage: ckv-meta [--auto-calibrate] io.json /absolute/path/to/socket");
  const char* path = argv[argc - 2];
  auto cfg = load(path);
#ifdef CKV_HAS_CALIBRATOR
  if (!cfg.sizing.ssd_count && (probe || cfg.auto_calibrate))
    cfg.calibration_input = path;
#else
  if (probe) throw std::invalid_argument("automatic calibration requires CUDA");
#endif
  return cfg;
}

uint32_t Profile::write_slots() const {
  auto n = stage_count(capacity, block_bytes, shards());
  // Small example pools must retain room for restores and fallback writes.
  if (staging_total)
    n = std::min<uint64_t>(n, (staging_total - 4096) / 2 / (slot_bytes() * shards()));
  return n;
}
std::string Profile::storage_identity() const {
  const char* layout = pages() ? "page-bf16-48x8x128" : "mla-bf16-27x576";
  return std::string("uring/") + layout + "/" + std::to_string(capacity) +
         "/" + std::to_string(disk_bytes()) + "/" + storage_path;
}
std::string Profile::identity() const {
  auto id = storage_identity();
  id += "|session/" + std::to_string(ranks) + "/" + std::to_string(chunk_bytes());
  if (staging_total)
    id += "/staging-v2/" + std::to_string(staging_total) + "/" +
          std::to_string(private_staging);
  // Older workers release disk pins before H2D. Do not mix these protocols.
  if (single_mla() && shared_reads())
    id += "/shared-read/alternate-primary-v2/" + std::to_string(mla_slots);
  return id + "|" + std::to_string(read_qd) + "/" +
         std::to_string(priority) + "/" + std::to_string(kbudget_bytes) +
         (mla_restore_high_priority ? "/mla-high" : "") +
         (mla_batch_dma ? "" : "/mla-scatter");
}
}  // namespace ckv
