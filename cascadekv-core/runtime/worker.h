// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <memory>
#include <optional>

#include "block_plan.h"

namespace cascadekv {
// Physical tensor organization is independent of the attention mechanism.
enum class DeviceLayout { Packed, SeparateKV };

struct Geometry {
  int rank, ranks, device, page, layers, width, blocks, capacity;
  uint64_t staging_bytes;
  std::string profile, directory;
  std::vector<uint64_t> pools;
  bool async = false;
  std::string metadata_socket, fingerprint;
  int value_width = 0;
  bool mla = false;
  int heads = 0;
  DeviceLayout layout = DeviceLayout::Packed;
};
class Worker {
 public:
  explicit Worker(const Geometry& geometry);
  ~Worker();
  void restore(const std::vector<Op>& reads,
               std::optional<uint64_t> producer = {});
  void submit(std::vector<Op> reads, const std::vector<ReadGroup>& groups,
              std::optional<uint64_t> producer = {});
  std::vector<std::string> finished();
  // For runtimes that allocate pages directly on each worker.
  size_t probe(const std::vector<std::string>& keys);
  std::vector<ckv::Ticket> acquire(const std::vector<std::string>& keys);
  std::vector<ckv::Ticket> reserve(const std::vector<std::string>& keys);
  void release(const std::vector<ckv::Ticket>& tickets);
  bool needs_device_fence() const;
  std::string wait_finished();
  // Optional, caller-owned fence. Keep it alive until ready() or worker teardown.
  struct WriteFence {
    size_t pending = 0;
  };
  void save(const std::vector<Op>& writes, uint64_t stream,
            WriteFence* fence = nullptr);
  bool ready(const WriteFence& fence);
  void flush();
  uint64_t read_bytes() const;

 private:
  struct State;
  std::unique_ptr<State> s;
};
}  // namespace cascadekv
