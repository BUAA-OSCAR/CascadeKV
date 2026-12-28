// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <memory>

#include "index.h"

namespace cascadekv {
enum class Stage { Base, CC, Scheduler, Full };
struct Geometry {
  int rank, ranks, device, page, layers, width, blocks, capacity;
  uint64_t staging_bytes;
  Stage stage;
  std::string profile, directory;
  std::vector<uint64_t> pools;  // CUDA pool(s) or two Ascend planes per layer.
  bool async = false;
  std::string metadata_socket, fingerprint;
  int value_width = 0;
  bool mla = false;
  int heads = 0;
};
class Worker {
 public:
  explicit Worker(const Geometry& geometry);
  ~Worker();
  void restore(const std::vector<Op>& reads);
  void submit(std::vector<Op> reads, const std::vector<ReadGroup>& groups);
  std::vector<std::string> finished();
  void save(const std::vector<Op>& writes, uint64_t stream);
  void flush();
  uint64_t read_bytes() const;

 private:
  struct State;
  std::unique_ptr<State> s;
};
}  // namespace cascadekv
