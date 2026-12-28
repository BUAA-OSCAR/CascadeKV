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
  return params.sizing(params.number("ssd_count", 65536),
                       params.number("stripe_kib", 1 << 20));
}
}  // namespace

// Cache measurements only. Chunk boundaries are a runtime scheduling choice.
std::string file::validate_probe(const Profile& cfg, int fd) {
  Json obj(json_object_from_fd(fd), json_object_put);
  Config result{obj.get()};
  if (!obj) throw std::runtime_error("invalid calibration output");
  KVLayout probe;
  probe.resolve_kv(result);
  if (cfg.storage_path != result.text("storage_path") ||
      probe.block_bytes != cfg.block_bytes ||
      probe.shape_id() != cfg.shape_id())
    throw std::runtime_error("I/O profile changed during calibration");
  if (probe.ranks != cfg.ranks ||
      (result.has("read_qd") ? result.number("read_qd", Profile::max_qd)
                             : Profile::default_qd) != cfg.read_qd)
    throw std::runtime_error("rank count or queue depth changed during calibration");
  auto bytes = select_chunk_size(cfg.block_bytes, measurements(result)).bytes;
  Json record(json_object_new_object(), json_object_put);
  json_object_object_add(
      record.get(), "chunk_sizing",
      json_object_get(result.field("chunk_sizing", json_type_object)));
  json_object_object_add(record.get(), "block_bytes",
                         json_object_new_int64(cfg.block_bytes));
  json_object_object_add(record.get(), "ranks",
                         json_object_new_int64(cfg.ranks));
  json_object_object_add(record.get(), "read_qd",
                         json_object_new_int64(cfg.read_qd));
  json_object_object_add(record.get(), "probe_core",
                         json_object_new_int64(cfg.cores.at(0)));
  json_object_object_add(record.get(), "chunk_bytes", json_object_new_int64(bytes));
  return json_object_to_json_string_ext(record.get(), JSON_C_TO_STRING_PRETTY);
}

void Profile::load_storage(Config cfg, const char*) {
  if (std::string_view(cfg.text("backend")) != "io_uring")
    throw std::invalid_argument("expected io_uring backend");
  storage_path = cfg.text("storage_path");
  if (!std::filesystem::path(storage_path).is_absolute() ||
      std::filesystem::path(storage_path).lexically_normal() == "/")
    throw std::invalid_argument("expected an absolute, dedicated storage_path");
  capacity = cfg.capacity_blocks(disk_bytes());
  if (block_bytes * ranks > (1ull << 30) ||
      extent_count() > UINT64_MAX / disk_bytes())
    throw std::invalid_argument("invalid io_uring geometry");
  if (cfg.has("auto_calibrate")) auto_calibrate = cfg.flag("auto_calibrate");
  // An explicit offline profile can retune an existing pool without rewriting it.
  try {
    if (cfg.has("chunk_sizing")) {
      Config params{cfg.field("chunk_sizing", json_type_object)};
      if (params.has("method") &&
          std::string_view(params.text("method")) != "calibrated")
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
  file::Fd root;
  root.fd = open(storage_path.c_str(), O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
  if (root.fd < 0 && errno == ENOENT) return;
  file::check(root, "open pool directory");
  file::PoolFiles files(root, *this);
  files.read_layout(root, *this, false);
  if (!sizing.ssd_count) file::load_pool_calibration(*this, root, files);
}

std::string file::calibration_name(const Profile& cfg) {
  // Bound the filename even for 64 workers. Only the owner CPU probes.
  std::string placement = std::to_string(cfg.cores.at(0)) + "-";
  return (cfg.nfs ? "calibration-nfs-" : "calibration-") + placement +
         std::to_string(cfg.ranks) + "-" +
         std::to_string(cfg.block_bytes) + "-" + std::to_string(cfg.read_qd) +
         ".json";
}

void file::load_pool_calibration(Profile& cfg, int root, const PoolFiles& files) {
  const auto cache = calibration_name(cfg);
  file::Fd saved;
  saved.fd =
      openat(root, cache.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
  if (saved.fd < 0) {
    if (errno != ENOENT) file::check(-1, "open pool calibration");
    return;
  }
  auto st = files.regular(saved, "pool calibration");
  if (st.st_size <= 0 || st.st_size > 8192)
    throw std::runtime_error("invalid pool calibration file");
  Json record(json_object_from_fd(saved), json_object_put);
  Config params{record.get()};
  if (!record ||
      uint64_t(params.number("block_bytes", 1ll << 30)) != cfg.block_bytes ||
      params.number("ranks", 64) != cfg.ranks)
    throw std::runtime_error("pool calibration geometry mismatch");
  if (params.number("probe_core", 1023, 0) != cfg.cores.at(0) ||
      params.number("read_qd", Profile::max_qd) != cfg.read_qd)
    throw std::runtime_error("pool calibration placement mismatch");
  cfg.sizing = measurements(params);
  cfg.calibrated_pool = true;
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

std::string Profile::storage_identity() const {
  auto layout = shape_id();
  return std::string("uring/") + layout + "/" + std::to_string(capacity) +
         "/" + std::to_string(disk_bytes()) + "/" +
         (pool_uuid.empty() ? storage_path : "uuid:" + pool_uuid);
}
std::string Profile::session_suffix() const {
  // A detached copy shares its UUID, never its live worker session.
  return pool_uuid.empty() ? "" : "|path/" + storage_path;
}
}  // namespace ckv
