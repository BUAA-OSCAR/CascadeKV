// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "ckv/profile.h"

namespace ckv {
struct IndexRow {
  uint32_t slot;
  uint64_t version;
  std::string key;
  uint64_t extent;
};

// A completed transfer must be durable before the next write.
struct SnapshotDevice {
  virtual ~SnapshotDevice() = default;
  virtual void release_split(uint64_t) {}
  bool page_tags = false;
  virtual void prepare_splits(uint32_t) {}
  // After a durable save, leave only safe-to-reuse slots in the batch.
  // Return true if another checkpoint is needed to release older references.
  virtual bool retire(std::vector<uint32_t>&) { return false; }
  virtual void start_checkpoint() {}
  uint32_t retire_threshold = 0;
  // Dense handles only live for one boot.
  virtual uint64_t persistent_id(uint64_t ref) const = 0;
  virtual uint64_t runtime_id(uint64_t id) const = 0;
  virtual void transfer(bool write, uint64_t offset, void* data,
                        size_t bytes) = 0;
};
std::unique_ptr<SnapshotDevice> open_snapshot_device(Profile& profile,
                                                     const std::string& pool);

class Snapshot {
 public:
  static constexpr uint64_t page = 4096;
  static constexpr uint64_t row_size = 136;
  static constexpr uint64_t stride() { return row_size + sizeof(uint64_t); }
  static constexpr uint64_t bank_size(uint32_t capacity) {
    return ((capacity * stride() + page - 1) / page) * page;
  }
  static constexpr uint64_t reserved(uint32_t capacity, uint64_t alignment) {
    return ((2 * page + 2 * bank_size(capacity) + alignment - 1) / alignment) *
           alignment;
  }
  Snapshot(SnapshotDevice& device, uint32_t capacity, std::string identity);
  std::vector<IndexRow> load();
  void save(const std::vector<IndexRow>& rows);

 private:
  SnapshotDevice& device;
  uint32_t capacity;
  size_t padded(size_t rows) const {
    return (rows * stride() + page - 1) / page * page;
  }
  std::string identity;
  uint64_t generation = 0;
  bool broken = false;
  uint64_t bank(uint64_t seq) const {
    return 2 * page + (seq % 2) * bank_size(capacity);
  }
};
}  // namespace ckv
