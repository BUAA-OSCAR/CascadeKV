// SPDX-License-Identifier: Apache-2.0
#include "ckv/profile.h"
#include "../calibration.h"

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
Profile Profile::service(int argc, char** argv) {
  const bool fresh =
      argc == 4 && std::string(argv[1]) == "--recreate-blobstore";
  const bool probe = argc == 4 && std::string(argv[1]) == "--auto-calibrate";
  const bool create = argc == 4 && std::string(argv[1]) == "--create-blobstore";
  if (argc != 3 && !fresh && !probe && !create)
    throw std::invalid_argument(
        "usage: ckv-meta [--create-blobstore | --auto-calibrate | --recreate-blobstore] io.json "
        "/absolute/path/to/socket");
  if (!probe) {
    auto profile = load(argv[argc - 2], fresh);
    profile.create_blobstore = create;
    return profile;
  }
  Json json(json_object_from_file(argv[2]), json_object_put);
  if (!json || !json_object_is_type(json.get(), json_type_object))
    throw std::invalid_argument("cannot open storage profile");
  json_object_object_add(json.get(), "auto_calibrate", json_object_new_boolean(true));
  return from_config({json.get()}, argv[2], false);
}

void Profile::load_storage(Config cfg, const char* path, bool fresh) {
  if (cfg.has("backend") && std::string_view(cfg.text("backend")) != "spdk")
    throw std::invalid_argument("expected spdk backend");
  if (!cfg.flag("allow_raw_nvme"))
    throw std::invalid_argument(
        "exclusive scratch NVMe access must be explicitly enabled");
  recreate_blobstore = fresh;
  shm_id = cfg.number("shm_id", INT32_MAX);
  offset_bytes = cfg.number("offset_mib", 1ll << 30) << 20;
  auto* devs = cfg.field("devices", json_type_array);
  std::set<std::string> used;
  for (size_t i = 0; i < json_object_array_length(devs); i++) {
    const auto* s = json_object_get_string(json_object_array_get_idx(devs, i));
    if (!s || !valid_bdf(s) || !used.insert(s).second)
      throw std::invalid_argument("missing or duplicate PCIe device");
    devices.emplace_back(s);
  }
  if (devices.empty() || devices.size() > 32 ||
      capacity >
          (UINT64_MAX - (offset_bytes * devices.size())) / block_bytes / ranks)
    throw std::invalid_argument("invalid NVMe geometry");
  sizing.ssd_count = devices.size();
  // Offline measurement ignores both the input estimates and sidecar.
  if (!path) return;
#ifdef CKV_HAS_CALIBRATOR
  constexpr bool default_probe = true;
#else
  constexpr bool default_probe = false;
#endif
  const bool automatic = cfg.has("auto_calibrate") ? cfg.flag("auto_calibrate") : default_probe;
  if (cfg.has("chunk_sizing")) {
    sizing = Config{cfg.field("chunk_sizing", json_type_object)}.sizing(
        devices.size(), stripe / 1024);
  } else if (block_bytes >= stripe * devices.size()) {
    auto file = std::string(path) + ".calibration.json";
    if (std::filesystem::exists(file)) {
      Json saved(json_object_from_file(file.c_str()), json_object_put);
      Config params{saved.get()};
      if (!saved || calibration_key(*this) != params.text("profile") ||
          !params.has("dseq_max_kib"))
        throw std::invalid_argument("incompatible SPDK calibration: " + file);
      sizing = params.sizing(devices.size(), stripe / 1024);
    } else if (automatic && calibration_limit() >= stripe * devices.size()) {
      calibration_file = file;
    }
  }
}

void save_calibration(const Profile& p) {
  const auto& calibration_file = p.calibration_file;
  const auto& s = p.sizing;
  auto c = select_chunk_size(p.block_bytes, s);
  std::unique_ptr<json_object, decltype(&json_object_put)> obj(
      json_object_new_object(), json_object_put);
  json_object_object_add(obj.get(), "profile",
                         json_object_new_string(calibration_key(p).c_str()));
  calibration::fields(obj.get(), s);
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
               s.ssd_gib_s, s.h2d_gib_s, s.control_us, c.optimum, c.minimum,
               c.target, c.bytes);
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
