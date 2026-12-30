// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/chunk_sizing.h"
#include "ckv/staging.h"
#include <array>
#include <string>
#include <vector>

namespace ckv {
struct Profile;
struct Config;
void load_devices(Profile&, Config);
void load_store_size(Profile&, Config);

constexpr uint64_t stripe = 128 * 1024;
constexpr uint64_t staging_page = 2ull << 20;
struct StorageOptions {
  static constexpr bool sparse_reads = false;
  static constexpr uint64_t pool_bytes = 0;
  static constexpr StagingLimits staging_limits{staging_page, 0};
  static constexpr unsigned default_qd = 4, max_qd = 256;
  std::vector<std::string> devices;
  uint32_t shm_id = 0;
  uint64_t offset_bytes = 0;
  // Only the offline tool changes the named-store catalog.
  enum class Action {
    Open,
    Format,
    List,
    Create,
    Delete,
    Check,
    Probe,
    Audit,
    Members,
    Repair,
    Reclaim
  };
  std::string confirm_store;
  uint64_t confirm_orphans = 0;
  Action action = Action::Open;
  // Offline command flags only. Never read these from a service profile.
  bool force_format = false, discard = false;
  bool init_device = false, check_zero = false;
  std::array<unsigned char, 16> member_uuid{};
  static constexpr uint64_t max_store_gib = 65536;
  uint64_t store_gib = 0;
  bool auto_store = false;
  std::string pool_name;
  bool formatting() const { return action == Action::Format; }
};
struct Address {
  size_t device;
  uint64_t offset;
  uint32_t length;
};
inline Address locate(uint64_t logical, uint64_t left, size_t devices) {
  auto s = logical / stripe;
  return {s % devices, (s / devices) * stripe + logical % stripe,
          uint32_t(std::min(left, stripe - logical % stripe))};
}
}  // namespace ckv
