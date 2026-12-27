// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/chunk_sizing.h"
#include <string>

namespace ckv {
struct StorageOptions {
  static constexpr unsigned default_qd = 32, max_qd = 128;
  std::string storage_path;
  std::string calibration_input;
  bool auto_calibrate = true;
  ChunkSizingInputs sizing{};
};
}  // namespace ckv
