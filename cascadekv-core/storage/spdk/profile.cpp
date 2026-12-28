// SPDX-License-Identifier: Apache-2.0
#include "ckv/profile.h"
#include "ckv/flight.h"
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

uint32_t Profile::write_slots() const {
  auto n = stage_count(capacity, block_bytes, shards());
  if (staging_total)
    n = std::min<uint64_t>(n, staging_total / 2 / (block_bytes * shards()));
  return n;
}

// Only recovered blocks written at a smaller TP need shared source shards.
// Keep the same-TP budget untouched. A flight ID has eight slot bits.
Profile::SplitPlan Profile::split_plan(uint64_t recovered) const {
  if (!pages() || !recovered) return {0, private_staging};
  const auto stride = disk_bytes() + disk_bytes() / 4096 * sizeof(ReadFence);
  const auto available = staging_total ? staging_total - write_slots() * disk_bytes()
                                       : 2ull << 30;
  const auto n = std::min<uint64_t>({256, recovered, available / 2 / stride});
  if (!n) throw std::invalid_argument("insufficient staging for a shared KV block");
  if (!staging_total) return {uint32_t(n), 0};
  const auto per_rank = (available - n * stride) / ranks / staging_page * staging_page;
  if (per_rank < block_bytes) throw std::invalid_argument("insufficient private staging");
  return {uint32_t(n), per_rank / block_bytes * block_bytes};
}

static void plan_staging(Profile& p) {
  if (p.replicated) p.mla_slots = window_count(p.capacity, p.block_bytes);
  if (!p.staging_total) return;

  // Charge each shared region once. Private mappings use 2 MiB huge pages.
  auto rounded = [](uint64_t n) {
    return (n + staging_page - 1) / staging_page * staging_page;
  };
  const auto writes = p.write_slots() * p.block_bytes * p.shards();
  const auto minimum = rounded(p.block_bytes) * p.ranks;
  if (!writes || rounded(writes) + minimum > p.staging_total)
    throw std::invalid_argument("staging_gib must fit shared writes and a block per rank");
  auto remaining = p.staging_total - rounded(writes);
  if (p.replicated) {
    // Keep space for a private fallback on every rank even with a small pool.
    const auto slot = p.block_bytes + fence_count(p.block_bytes) * sizeof(ReadFence);
    auto available = remaining - minimum;
    if (rounded(slot) > available)
      throw std::invalid_argument("staging_gib too small for shared MLA reads");
    const auto limit = std::min(available, std::max(rounded(slot), remaining / 2));
    p.mla_slots = std::min<uint64_t>(p.mla_slots, limit / staging_page * staging_page / slot);
    remaining -= rounded(p.mla_slots * slot);
  }
  const auto per_rank = remaining / p.ranks / staging_page * staging_page;
  p.private_staging = per_rank / p.block_bytes * p.block_bytes;
}

void Profile::load_storage(Config cfg, const char* path, bool fresh) {
  if (cfg.has("backend") && std::string_view(cfg.text("backend")) != "spdk")
    throw std::invalid_argument("expected spdk backend");
  if (!cfg.flag("allow_raw_nvme"))
    throw std::invalid_argument(
        "exclusive scratch NVMe access must be explicitly enabled");
  // A byte count alone cannot prove that all ranks have identical data.
  // Preserve existing raw pools unless the model describes the MLA layout.
  if (cfg.has("model_config")) {
    if (replicated && format != Format::Mla)
      throw std::invalid_argument("replicated_mla requires an MLA model");
    if (single_mla() && ranks > 1 && cfg.has("replicated_mla") && !replicated)
      throw std::invalid_argument("remove replicated_mla=false for portable MLA");
    replicated = primary_only();
  } else {
    format = Format::Other;  // original per-rank pool
  }
  capacity = cfg.capacity_blocks(disk_bytes() * disk_shards());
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
  plan_staging(*this);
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
  geometry.staging_total = geometry.kbudget_bytes = 0;
  geometry.mla_restore_high_priority = geometry.mla_batch_dma = true;
  if (portable()) {
    geometry.block_bytes = disk_bytes();
    geometry.ranks = 1;
    geometry.replicated = false;
  }
  return geometry.identity();
}
std::string Profile::identity() const {
  auto s = std::to_string(shm_id) + "/" + std::to_string(ranks) + "/" +
           std::to_string(capacity) + "/" + std::to_string(block_bytes) + "/" +
           std::to_string(offset_bytes) + "/" + std::to_string(priority) + "/" +
           std::to_string(replicated);
  for (const auto& addr : devices) s += "/" + addr;
  if (staging_total)
    s += "|staging-v1/" + std::to_string(staging_total) + "/" +
         std::to_string(private_staging) + "/" + std::to_string(mla_slots);
  if (portable()) s += pages() ? "|page-v1" : "|mla-v1";
  if (kbudget_bytes) s += "|budget/" + std::to_string(kbudget_bytes);
  if (!mla_restore_high_priority) s += "|mla-normal";
  if (!mla_batch_dma) s += "|mla-scatter";
  return s + "|blobstore-index-v1";
}
}  // namespace ckv
