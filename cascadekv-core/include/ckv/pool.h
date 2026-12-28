// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/snapshot.h"

namespace ckv {
// Offline transfers operate on complete on-disk blocks, independent of the
// worker's TP, staging windows and chunk size. IDs here are one-based.
enum class PoolMode { Live, Inspect, Create, Import };
struct PoolDevice : SnapshotDevice {
  static constexpr size_t window = 8u << 20;
  virtual void block(bool write, uint64_t id, size_t offset, void* data,
                     size_t bytes) = 0;
};
std::unique_ptr<PoolDevice> open_pool_device(Profile&, PoolMode);
bool pristine(SnapshotDevice&);
}  // namespace ckv
