// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "block.h"
#include "transfer.h"
#include "worker.h"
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
struct Transfer;
Queue* start_queue(const Transfer&, int device, int batch, int depth,
                   const uint64_t* streams, const uint64_t* scratch,
                   int stream_count = kMaxStreams);
}  // namespace device
}  // namespace cascadekv
