// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "block.h"
#include "transfer.h"
#include "worker.h"
#include <initializer_list>
#include <stdexcept>

namespace cascadekv {
inline void check(int rc, const char* action) {
  if (rc)
    throw std::runtime_error(std::string(action) +
                             " failed: " + std::to_string(rc));
}
constexpr int kBatch = 4;
constexpr int kMaxStreams = 2;
constexpr int kDualStreamDepth = 4;
constexpr int kMlaBatchDepth = 8;
namespace device {
struct HostBuffer {
  void* base;
  uint64_t bytes;
};
using HostBuffers = std::initializer_list<HostBuffer>;
}  // namespace device
}  // namespace cascadekv
