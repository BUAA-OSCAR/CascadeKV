// SPDX-License-Identifier: Apache-2.0
#include "ckv/profile.h"
#include "ckv/io.h"

#include <json-c/json.h>
#include <algorithm>
#include <memory>
#include <unistd.h>
#include <filesystem>
#include <cinttypes>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string_view>

namespace ckv {
static bool valid_bdf(std::string_view bdf) {
  constexpr auto hex = "0123456789abcdef";
  return bdf.size() == 12 && bdf[4] == ':' && bdf[7] == ':' && bdf[10] == '.' &&
         bdf.substr(0, 4).find_first_not_of(hex) == bdf.npos &&
         bdf.substr(5, 2).find_first_not_of(hex) == bdf.npos &&
         bdf.substr(8, 2).find_first_not_of(hex) == bdf.npos && bdf[8] <= '1' &&
         bdf[11] >= '0' && bdf[11] <= '7';
}
static std::string calibration_key(const Profile& p) {
  std::string key = "spdk-v1/" + std::to_string(p.read_qd) + "/" +
                    std::to_string(p.priority) + "/" + std::to_string(p.ranks) +
                    "/" + std::to_string(p.block_bytes);
  for (auto& device : p.devices) key += "/" + device;
  return key;
}
Profile Profile::load(const char* path, bool fresh) {
  std::unique_ptr<json_object, decltype(&json_object_put)> json(
      json_object_from_file(path), json_object_put);
  if (!json) throw std::invalid_argument("cannot open storage profile");
  auto field = [&](const char* key, json_type type) {
    json_object* obj;
    if (!json_object_object_get_ex(json.get(), key, &obj) ||
        !json_object_is_type(obj, type))
      throw std::invalid_argument(std::string("invalid field ") + key);
    return obj;
  };
  auto number = [&](const char* key, int64_t max) {
    int64_t n = json_object_get_int64(field(key, json_type_int));
    if (n <= 0 || n > max) throw std::invalid_argument(key);
    return n;
  };
  Profile p{};
  p.ranks = number("ranks", 64);
  p.capacity = number("capacity", INT32_MAX);
  p.shm_id = number("shm_id", INT32_MAX);
  p.block_bytes = number("block_bytes", 1ll << 30);
  p.offset_bytes = number("offset_mib", 1ll << 30) << 20;
  if (json_object_object_get_ex(json.get(), "read_qd", nullptr))
    p.read_qd = number("read_qd", CKV_MAX_INFLIGHT);
  p.priority =
      json_object_get_boolean(field("read_priority", json_type_boolean));
  p.replicated =
      json_object_get_boolean(field("replicated_mla", json_type_boolean));
  if (!json_object_get_boolean(field("allow_raw_nvme", json_type_boolean)))
    throw std::invalid_argument(
        "exclusive scratch NVMe access must be explicitly enabled");
  auto* devs = field("devices", json_type_array);
  std::set<std::string> used;
  for (size_t i = 0; i < json_object_array_length(devs); i++) {
    const auto* s = json_object_get_string(json_object_array_get_idx(devs, i));
    if (!s || !valid_bdf(s) || !used.insert(s).second)
      throw std::invalid_argument("missing or duplicate PCIe device");
    p.devices.emplace_back(s);
  }
  if (p.devices.empty() || p.devices.size() > 32 || p.block_bytes % 4096 ||
      p.capacity > (UINT64_MAX - (p.offset_bytes * p.devices.size())) /
                       p.block_bytes / p.ranks)
    throw std::invalid_argument("invalid NVMe geometry");
  json_object* params = nullptr;
  std::unique_ptr<json_object, decltype(&json_object_put)> saved(
      nullptr, json_object_put);
  if (json_object_object_get_ex(json.get(), "chunk_sizing", &params)) {
    params = field("chunk_sizing", json_type_object);
  } else if (json_object_object_get_ex(json.get(), "auto_calibrate", nullptr) &&
             json_object_get_boolean(
                 field("auto_calibrate", json_type_boolean)) &&
             p.block_bytes >= stripe * p.devices.size()) {
    auto file = std::string(path) + ".calibration.json";
    if (std::filesystem::exists(file)) {
      saved.reset(json_object_from_file(file.c_str()));
      json_object* key;
      if (!saved || !json_object_object_get_ex(saved.get(), "profile", &key) ||
          !json_object_is_type(key, json_type_string) ||
          calibration_key(p) != json_object_get_string(key))
        throw std::invalid_argument("incompatible SPDK calibration: " + file);
      params = saved.get();
    } else if (fresh) {
      p.calibration_file = file;
    } else {
      throw std::invalid_argument("missing SPDK calibration: " + file);
    }
  }
  if (params) {
    auto positive = [&](const char* key) {
      json_object* v;
      if (!json_object_object_get_ex(params, key, &v) ||
          (!json_object_is_type(v, json_type_double) &&
           !json_object_is_type(v, json_type_int)))
        throw std::invalid_argument(key);
      auto value = json_object_get_double(v);
      if (!(value > 0 && value <= 1e6)) throw std::invalid_argument(key);
      return value;
    };
    p.control_us = positive("control_us");
    p.ssd_gib_s = positive("ssd_gib_s");
    p.h2d_gib_s = positive("h2d_gib_s");
    auto kib = [&](const char* name) {
      auto v = positive(name);
      if (v != std::floor(v)) throw std::invalid_argument(name);
      return uint32_t(v);
    };
    p.seq_kib =
        kib(json_object_object_get_ex(params, "dseq_kib", nullptr) ? "dseq_kib"
                                                                   : "seq_kib");
    if (saved || json_object_object_get_ex(params, "dseq_max_kib", nullptr))
      p.seq_max_kib = kib("dseq_max_kib");
    p.choice();
  }
  if (json_object_object_get_ex(json.get(), "index_path", nullptr))
    throw std::invalid_argument(
        "index_path is unsupported. Use ckv-meta with a Blobstore pool");
  auto core = json_object_get_int64(field("snapshot_core", json_type_int));
  if (core < 0 || core >= 1024)
    throw std::invalid_argument("invalid snapshot_core");
  p.snapshot_core = core;
  if (json_object_object_get_ex(json.get(), "snapshot_interval_ms", nullptr))
    p.snapshot_interval_ms = number("snapshot_interval_ms", INT32_MAX);
  if (json_object_object_get_ex(json.get(), "recreate_blobstore", nullptr) &&
      json_object_get_boolean(field("recreate_blobstore", json_type_boolean)))
    throw std::invalid_argument(
        "recreate_blobstore is unsafe in a persistent profile. Use ckv-meta "
        "--recreate-blobstore only on disposable drives");
  auto* cores = field("cores", json_type_array);
  std::set<int> cpus;
  for (size_t i = 0; i < json_object_array_length(cores); i++) {
    auto* obj = json_object_array_get_idx(cores, i);
    int core = json_object_get_int(obj);
    if (!json_object_is_type(obj, json_type_int) || core < 0 || core >= 1024 ||
        !cpus.insert(core).second)
      throw std::invalid_argument("invalid SPDK core");
    p.cores.push_back(core);
  }
  if (cpus.count(p.snapshot_core))
    throw std::invalid_argument("snapshot_core overlaps a worker");
  if (p.cores.size() != p.ranks)
    throw std::invalid_argument("one core per rank required");
  return p;
}
ChunkSizingResult Profile::choice() const {
  return select_chunk_size(
      block_bytes, {ssd_gib_s, h2d_gib_s, control_us, seq_kib, devices.size(),
                    stripe / 1024, seq_max_kib});
}
uint64_t Profile::chunk_bytes() const {
  return choice().bytes;
}

uint64_t Profile::calibration_limit() const {
  // The per-read budget also bounds the stride of the prewrite loop.
  const uint64_t budget = (256u << 20) / read_qd;
  return std::min<uint64_t>({8u << 20, block_bytes, budget - budget % 4096});
}

void Profile::save_calibration() const {
  auto c = choice();
  std::unique_ptr<json_object, decltype(&json_object_put)> obj(
      json_object_new_object(), json_object_put);
  auto add = [&](const char* k, json_object* v) {
    json_object_object_add(obj.get(), k, v);
  };
  add("profile", json_object_new_string(calibration_key(*this).c_str()));
  add("control_us", json_object_new_double(control_us));
  add("ssd_gib_s", json_object_new_double(ssd_gib_s));
  add("h2d_gib_s", json_object_new_double(h2d_gib_s));
  add("dseq_kib", json_object_new_int64(seq_kib));
  add("dseq_max_kib", json_object_new_int64(seq_max_kib));
  std::string tmp = calibration_file + ".XXXXXX";
  int fd = mkstemp(tmp.data());
  if (fd < 0) throw std::runtime_error("cannot create calibration file");
  int rc = json_object_to_fd(fd, obj.get(), JSON_C_TO_STRING_PRETTY);
  if (close(fd) || rc || rename(tmp.c_str(), calibration_file.c_str())) {
    unlink(tmp.c_str());
    throw std::runtime_error("cannot publish calibration file");
  }
  std::fprintf(stderr,
               "CascadeKV calibrated SSD=%.3f H2D=%.3f GiB/s control=%.3f us "
               "Dstar=%.1f Dmin=%" PRIu64 " target=%.1f chunk=%" PRIu64 "\n",
               ssd_gib_s, h2d_gib_s, control_us, c.optimum, c.minimum, c.target,
               c.bytes);
}
std::string Profile::storage_identity() const {
  // Runtime choices must match live peers, but may change between boots.
  auto geometry = *this;
  geometry.priority = false;
  geometry.shm_id = 0;
  return geometry.identity();
}
std::string Profile::identity() const {
  auto s = std::to_string(shm_id) + "/" + std::to_string(ranks) + "/" +
           std::to_string(capacity) + "/" + std::to_string(block_bytes) + "/" +
           std::to_string(offset_bytes) + "/" + std::to_string(priority) + "/" +
           std::to_string(replicated);
  for (const auto& addr : devices) s += "/" + addr;
  return s + "|blobstore-index-v1";
}
}  // namespace ckv
