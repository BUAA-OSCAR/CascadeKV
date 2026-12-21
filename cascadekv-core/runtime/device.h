// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "block.h"
#include "transfer.h"
#include "worker.h"

namespace cascadekv {
constexpr int kBatch = 4;
constexpr int kMaxDepth = 4;
namespace device {
struct Transfer;
Queue* start_queue(const Transfer&, int device, int batch, int depth,
                   const uint64_t* streams, const uint64_t* scratch);
}  // namespace device
}  // namespace cascadekv
