// SPDX-License-Identifier: Apache-2.0
#include "ckv/profile.h"
#include "ckv/io.h"
#include "paper_chunk.h"
#include "file_blob.h"
#include <fcntl.h>
#include <sys/stat.h>
#include <json-c/json.h>
#include <filesystem>
#include <memory>
#include <set>
#include <stdexcept>

namespace ckv {
namespace {
uint64_t calibrated_chunk(json_object* root, uint64_t block_bytes) try {
  json_object* params = nullptr;
  if (json_object_object_get_ex(root, "chunk_sizing", &params) &&
      !json_object_is_type(params, json_type_object))
    throw std::invalid_argument("chunk_sizing must be an object");
  // The only sizing policy is paper. Allow an explicit method for
  // previously calibrated profiles and reject incomplete measurements.
  json_object* method = nullptr;
  const bool named = params && json_object_object_get_ex(params, "method", &method);
  if (named && (!json_object_is_type(method, json_type_string) ||
                std::string(json_object_get_string(method)) != "paper"))
    throw std::invalid_argument(
        "io_uring supports only paper sizing");
  if (params && json_object_object_length(params) > int(named)) {
    json_object* old = nullptr;
    if (json_object_object_get_ex(params, "seq_kib", &old))
      throw std::invalid_argument("paper mode uses dseq_kib per SSD, not seq_kib");
    auto measured = [&](const char* key) {
      auto* v = json_object_object_get(params, key);
      if (!json_object_is_type(v, json_type_double) &&
          !json_object_is_type(v, json_type_int))
        throw std::invalid_argument(std::string("missing or invalid ") + key);
      return json_object_get_double(v);
    };
    auto geometry = [&](const char* key) -> uint64_t {
      auto* v = json_object_object_get(params, key);
      if (!json_object_is_type(v, json_type_int) || json_object_get_int64(v) <= 0)
        throw std::invalid_argument(std::string("missing or invalid ") + key);
      return json_object_get_int64(v);
    };
    PaperInputs inputs{measured("ssd_gib_s"), measured("h2d_gib_s"),
                       measured("control_us"), geometry("dseq_kib"),
                       geometry("ssd_count"), geometry("stripe_kib")};
    json_object* upper = nullptr;
    if (json_object_object_get_ex(params, "dseq_max_kib", &upper))
      inputs.dseq_max_kib = geometry("dseq_max_kib");
    return paper_chunk(block_bytes, inputs).bytes;
  }
  return 0;
} catch (const std::invalid_argument& e) {
  throw std::invalid_argument(std::string(e.what()) +
      "\nRemove incomplete chunk_sizing to auto-calibrate a new CUDA pool."
      "\nTo fill chunk_sizing offline, run on idle hardware (example):"
      "\n  ckv-calibrate io.json > io.calibrated.json"
      "\nUse your input path and a new output file. Restart with the new profile."
      "\nFor the 1 MiB fallback, omit chunk_sizing and set auto_calibrate to false.");
}
}  // namespace

// Store only the verified measurements and immutable geometry. Retain
// the selected size so changes to rounding cannot silently reopen a pool.
std::string Profile::validate_probe(int fd) const {
  std::unique_ptr<json_object, decltype(&json_object_put)> obj(
      json_object_from_fd(fd), json_object_put);
  if (!json_object_is_type(obj.get(), json_type_object))
    throw std::runtime_error("ckv-calibrate returned invalid JSON");
  auto* dir = json_object_object_get(obj.get(), "storage_path");
  if (!json_object_is_type(dir, json_type_string) ||
      storage_path != json_object_get_string(dir) ||
      json_object_get_int64(json_object_object_get(obj.get(), "block_bytes")) !=
          int64_t(block_bytes))
    throw std::runtime_error("I/O profile changed during calibration");
  auto bytes = calibrated_chunk(obj.get(), block_bytes);
  if (!bytes || (kbudget_bytes && kbudget_bytes < bytes))
    throw std::runtime_error("invalid calibration or insufficient kbudget_mib");
  std::unique_ptr<json_object, decltype(&json_object_put)> result(
      json_object_new_object(), json_object_put);
  json_object_object_add(result.get(), "chunk_sizing",
      json_object_get(json_object_object_get(obj.get(), "chunk_sizing")));
  json_object_object_add(result.get(), "block_bytes", json_object_new_int64(block_bytes));
  json_object_object_add(result.get(), "chunk_bytes", json_object_new_int64(bytes));
  json_object_object_add(result.get(), "ranks", json_object_new_int64(ranks));
  return json_object_to_json_string_ext(result.get(), JSON_C_TO_STRING_PRETTY);
}

bool Profile::load_pool_calibration() {
  const auto cache = storage_path + "/calibration.json";
  file::Fd saved;
  saved.fd = open(cache.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
  if (saved.fd >= 0) {
    struct stat st{};
    file::check(fstat(saved, &st), "stat pool calibration");
    if (!S_ISREG(st.st_mode) || st.st_uid != geteuid() || st.st_nlink != 1 ||
        st.st_size <= 0 || st.st_size > 8192)
      throw std::runtime_error("invalid pool calibration file");
    std::unique_ptr<json_object, decltype(&json_object_put)> record(
        json_object_from_fd(saved), json_object_put);
    if (!json_object_is_type(record.get(), json_type_object))
      throw std::runtime_error("invalid pool calibration JSON");
    auto matches = [&](const char* key, int64_t expected) {
      auto* v = json_object_object_get(record.get(), key);
      return json_object_is_type(v, json_type_int) && json_object_get_int64(v) == expected;
    };
    try {
      paper_chunk_bytes = calibrated_chunk(record.get(), block_bytes);
    } catch (const std::invalid_argument&) {
      throw std::runtime_error("invalid measurements in " + cache);
    }
    if (!paper_chunk_bytes || !matches("chunk_bytes", paper_chunk_bytes) ||
        !matches("block_bytes", block_bytes) || !matches("ranks", ranks))
      throw std::runtime_error("pool calibration geometry mismatch");
    calibrated_pool = true;
    return true;
  } else if (errno != ENOENT) {
    file::check(-1, "open pool calibration");
  }
  return false;
}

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
  json_object* high_priority = nullptr;
  if (json_object_object_get_ex(root.get(), "mla_restore_high_priority",
                                &high_priority)) {
    if (!json_object_is_type(high_priority, json_type_boolean))
      throw std::invalid_argument("mla_restore_high_priority must be a boolean");
    p.mla_restore_high_priority = json_object_get_boolean(high_priority);
  }
  json_object* budget = nullptr;
  if (json_object_object_get_ex(root.get(), "kbudget_mib", &budget))
    p.kbudget_bytes = uint64_t(integer("kbudget_mib", 0, INT32_MAX)) << 20;
  p.priority = json_object_get_boolean(get("read_priority", json_type_boolean));
  if (json_object_get_boolean(
          json_object_object_get(root.get(), "replicated_mla")))
    throw std::invalid_argument("replicated MLA requires SPDK");
  if (p.block_bytes % 4096)
    throw std::invalid_argument("block_bytes must be a multiple of 4096");
  json_object* automatic = nullptr;
  if (json_object_object_get_ex(root.get(), "auto_calibrate", &automatic)) {
    if (!json_object_is_type(automatic, json_type_boolean))
      throw std::invalid_argument("auto_calibrate must be a boolean");
    p.auto_calibrate = json_object_get_boolean(automatic);
  }
  // The owner decides whether to probe only after validating user input.
  if (!p.load_pool_calibration())
    p.paper_chunk_bytes = calibrated_chunk(root.get(), p.block_bytes);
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
  if (p.slot_bytes() > (1ull << 30) ||
      p.slot_bytes() * p.ranks > (1ull << 30) ||
      p.extent_count() > UINT64_MAX / p.slot_bytes())
    throw std::invalid_argument("invalid io_uring geometry");
  if (p.kbudget_bytes && p.kbudget_bytes < p.chunk_bytes())
    throw std::invalid_argument("kbudget_mib must fit at least one chunk");
  return p;
}

uint64_t Profile::chunk_bytes() const {
  if (paper_chunk_bytes) return paper_chunk_bytes;
  return std::min(block_bytes, default_chunk_bytes);
}
std::string Profile::storage_identity() const {
  return "uring-v2/" + std::to_string(ranks) + "/" + std::to_string(capacity) +
         "/" + std::to_string(block_bytes) + "/" +
         std::to_string(chunk_bytes()) + "/" + storage_path;
}
std::string Profile::identity() const {
  return storage_identity() + "|" + std::to_string(read_qd) + "/" +
         std::to_string(priority) + "/" + std::to_string(kbudget_bytes) +
         (mla_restore_high_priority ? "/mla-high" : "");
}
}  // namespace ckv
