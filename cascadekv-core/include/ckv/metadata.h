// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/staging.h"
#include <atomic>
#include <cstdint>
#include <mutex>
#include <memory>
#include <string>
#include <vector>

namespace ckv {
// Resolve the private budget at join, after recovering the writer TP tags.
struct WorkerPlan {
  KVLayout kv;
  uint64_t private_bytes = 0;
  bool explicit_budget = false;
  ReadMode mode = ReadMode::Fixed;
};

// The service publishes one extent per key. Workers publish staging
// readiness separately after their D2H fences.
// Disk pins end after the last SSD chunk. Host pins cover H2D as well.
class SharedTable {
 public:
  // Only the metadata server creates the memfd. Each joining worker
  // receives a descriptor once, before the first device transfer.
  SharedTable(uint32_t windows, uint32_t shards, uint32_t capacity,
              int socket = -1);
  void map(uint32_t slot, uint64_t generation, uint64_t extent);
  uint64_t unmap(uint32_t slot);
  uint64_t resolve(uint32_t slot, uint64_t generation) const;
  ~SharedTable();
  SharedTable(const SharedTable&) = delete;
  SharedTable& operator=(const SharedTable&) = delete;
  // Pass the mapping and a rank-bound endpoint. Return the server end.
  int share(int socket) const;
  void stage(int rank, uint32_t window, uint64_t version);
  bool staged(uint32_t window, uint64_t version) const;

 private:
  uint64_t* cells_;
  uint32_t windows_, shards_, capacity_;
  size_t bytes_;
  uint64_t* mapping(uint32_t slot) const {
    return cells_ + size_t(windows_) * shards_ + size_t(slot) * 2;
  }
  int fd_;
};
struct Ticket {
  uint64_t generation = 0, lease = 0;
  uint32_t slot = 0, stage = 0;
  uint64_t flight = 0;
};
// Local IPC only. An engine ID is private to its scheduler and TP workers.
// All clients of one socket must agree on the model and physical layout.
class Metadata {
 public:
  Metadata(const std::string& socket, const std::string& profile,
           const std::string& engine, const std::string& fingerprint, int rank,
           int ranks, int capacity);
  ~Metadata();
  const WorkerPlan& plan() const { return plan_; }
  const std::string& pool() const { return pool_; }
  // Non-owning prefix match. Call acquire only after assigning device pages.
  size_t probe(const std::vector<std::string>& keys);
  std::vector<Ticket> acquire(const std::vector<std::string>& keys);
  std::vector<Ticket> reserve(const std::vector<std::string>& keys);
  void publish(uint32_t stage, uint64_t version);
  uint64_t extent(uint32_t slot, uint64_t generation) const;
  uint64_t evictions();
  void commit(Ticket t) { commit_batch({t}); }
  void commit_batch(const std::vector<Ticket>& tickets);
  // One-way on the worker's own completion socket. Only flush waits for
  // preceding notifications to have been applied to the directory.
  void read_done(const std::vector<Ticket>& tickets);
  void buffer_done(const std::vector<Ticket>& tickets);
  void flush();
  // Synchronous release for callers managing an entire lease directly.
  void release(const std::vector<Ticket>& tickets);
  void cancel(const std::vector<Ticket>& tickets);

 private:
  std::atomic<bool> failed_{false};
  void invalidate();
  std::vector<Ticket> call(uint32_t op, const std::string& payload,
                           size_t expected = 0);
  std::vector<Ticket> request_keys(uint32_t op, const std::vector<std::string>& keys);
  void acknowledge(uint32_t op, const std::vector<Ticket>& tickets);
  std::string pool_;
  WorkerPlan plan_;
  int rank_;
  std::unique_ptr<SharedTable> publication_;
  int fd_ = -1, completions_ = -1;
  std::mutex mutex_;
  void notify(char op, const std::vector<Ticket>& tickets);
};
}  // namespace ckv
