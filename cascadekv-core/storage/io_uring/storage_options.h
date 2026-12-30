// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/chunk_sizing.h"
#include "ckv/staging.h"
#include <string>

namespace ckv {
struct StorageOptions {
  static constexpr bool sparse_reads = true;
  static constexpr StagingLimits staging_limits{4096, 4096};
  static constexpr unsigned default_qd = 32, max_qd = 128;
  std::string storage_path;
  std::string pool_uuid;
  uint64_t pool_bytes = 0;
  bool nfs = false;
};
}  // namespace ckv
