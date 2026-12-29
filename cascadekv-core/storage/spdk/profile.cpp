// SPDX-License-Identifier: Apache-2.0
#include "ckv/profile.h"
#include "ckv/flight.h"
#include "../config.h"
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
void load_devices(Profile& p, Config cfg) {
  auto& devices = p.devices;
  if (cfg.has("backend") && std::string_view(cfg.text("backend")) != "spdk")
    throw std::invalid_argument("expected spdk backend");
  if (!cfg.flag("allow_raw_nvme"))
    throw std::invalid_argument(
        "exclusive scratch NVMe access must be explicitly enabled");
  p.shm_id = cfg.number("shm_id", INT32_MAX);
  p.offset_bytes = cfg.number("offset_mib", 1ll << 30, 0) << 20;
  auto* devs = cfg.field("devices", json_type_array);
  std::set<std::string> used;
  for (size_t i = 0; i < json_object_array_length(devs); i++) {
    const auto* s = json_object_get_string(json_object_array_get_idx(devs, i));
    if (!s || !valid_bdf(s) || !used.insert(s).second)
      throw std::invalid_argument("missing or duplicate PCIe device");
    devices.emplace_back(s);
  }
  if (devices.empty() || devices.size() > 32)
    throw std::invalid_argument("invalid device count");
}

void load_store_size(Profile& p, Config cfg) {
  p.auto_store = !cfg.has("store_gib");
  if (!p.auto_store)
    p.store_gib = cfg.number("store_gib", Profile::max_store_gib, 4);
}

void Profile::load_storage(Config cfg, const char*) {
  load_devices(*this, cfg);
  if (cfg.has("store_gib") || cfg.has("pool_name")) {
    load_store_size(*this, cfg);
    pool_name = cfg.text("pool_name");
    if (pool_name.empty() || pool_name.size() > 95 ||
        pool_name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOP"
                                    "QRSTUVWXYZ0123456789-_.") !=
            std::string::npos ||
        pool_name == "." || pool_name == ".." ||
        pool_name.size() != size_t(json_object_get_string_len(
                                cfg.field("pool_name", json_type_string))))
      throw std::invalid_argument("invalid pool_name");
    if (!disk_bytes() || disk_bytes() > (1ull << 30))
      throw std::invalid_argument("KV block exceeds SPDK data cluster");
  }
  capacity = cfg.capacity_blocks(disk_bytes());
  if (store_gib && capacity > (store_gib << 30) / disk_bytes())
    throw std::invalid_argument("capacity exceeds store_gib");
  if (capacity >
      (UINT64_MAX - (offset_bytes * devices.size())) / block_bytes / ranks)
    throw std::invalid_argument("invalid NVMe geometry");
}

std::string Profile::storage_identity(bool session) const {
  auto id = "spdk/" + shape_id() + "/" + std::to_string(capacity) + "/" +
            std::to_string(offset_bytes);
  for (const auto& addr : devices) id += "/" + addr;
  if (named_store()) {
    // Workers join before probing PCI. Snapshots always use the resolved size.
    const auto size = session && auto_store ? "auto" : std::to_string(store_gib);
    id += "/v2/" + size + "/" + pool_name;
  }
  return id;
}
std::string Profile::session_suffix() const {
  return "/" + std::to_string(shm_id);
}

Profile Profile::service(int argc, char** argv) {
  const bool create = argc == 4 && std::string_view(argv[1]) == "--create-blobstore";
  if (argc != 3 && !create)
    throw std::invalid_argument(
        "usage: ckv-meta [--create-blobstore] io.json /absolute/path/to/socket");
  auto cfg = load(argv[argc - 2]);
  cfg.create_blobstore = create;
  std::fprintf(stderr, "CascadeKV chunk source=%s chunk_bytes=%lu\n",
               cfg.sizing.ssd_count ? "calibration.json" : "default", cfg.chunk_bytes());
  return cfg;
}
}  // namespace ckv
