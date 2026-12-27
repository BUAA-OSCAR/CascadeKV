// SPDX-License-Identifier: Apache-2.0
#include "ckv/profile.h"
#include "../config.h"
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
  if (!obj || cfg.storage_path != result.text("storage_path") ||
      uint64_t(result.number("block_bytes", 1ll << 30)) != cfg.block_bytes)
    throw std::runtime_error("I/O profile changed during calibration");
  select_chunk_size(cfg.block_bytes, measurements(result));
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
  if (block_bytes * ranks > (1ull << 30))
    throw std::invalid_argument("invalid io_uring geometry");
  if (cfg.has("auto_calibrate")) auto_calibrate = cfg.flag("auto_calibrate");
  // An explicit offline profile can retune an existing pool without rewriting it.
  if (cfg.has("chunk_sizing")) {
    Config params{cfg.field("chunk_sizing", json_type_object)};
    if (json_object_object_length(params.obj) > int(params.has("method"))) {
      sizing = measurements(cfg);
      return;
    }
  }
  const auto cache = storage_path + "/calibration.json";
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
  if (params.has("read_qd") && params.number("read_qd", max_qd) != read_qd)
    std::fprintf(stderr,
                 "CascadeKV: cached calibration used a different read_qd. "
                 "Supply a new chunk_sizing profile to retune.\n");
  // v2 also recorded the result of its old rounding rule. Ignore that field.
  sizing = measurements(params);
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

std::string file::geometry(const Profile& cfg) {
  return std::to_string(cfg.ranks) + "/" + std::to_string(cfg.capacity) + "/" +
         std::to_string(cfg.block_bytes) + "/";
}
std::string Profile::storage_identity() const {
  return "uring-v3/" + file::geometry(*this) + storage_path;
}
std::string Profile::identity() const {
  return storage_identity() + "|" + std::to_string(chunk_bytes()) + "/" +
         std::to_string(read_qd) + "/" + std::to_string(priority);
}
}  // namespace ckv
