// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/metadata.h"
#include <memory>
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cascadekv {
constexpr int kBlock = ckv::KVLayout::tokens;
constexpr int kReaders = 6;
struct Op {
  uint64_t version;
  uint32_t slot, skip;
  std::array<uint32_t, 16> pages;
  uint64_t lease = 0, flight = 0, stage = 0;
};
using ReadGroup =
    std::pair<std::string, size_t>;  // Request id and block count.
struct Plan {
  std::vector<Op> reads, writes;
  std::vector<ReadGroup> groups;
};

// Whole-block ablations rendezvous across ranks before starting H2D.
// No cache keys, addresses or publication state live in this mapping.
class CpuBarrier {
 public:
  CpuBarrier(const std::string& path, int ranks, bool owner);
  ~CpuBarrier();
  CpuBarrier(const CpuBarrier&) = delete;
  void wait_cpu(int rank, int lane, uint64_t sequence);

 private:
  uint64_t* cells_;
  std::string path_;
  int ranks_;
  bool owner_;
};

class Index {
 public:
  Index(std::string path, int capacity, int ranks, int page, bool async,
        bool grouped, const std::string& profile, const std::string& socket,
        const std::string& fingerprint);
  int lookup(const std::string& rid, const std::vector<std::string>& keys,
             int tokens, int local);
  void allocate(const std::string& rid, std::vector<uint32_t> pages,
                int external);
  void extend(const std::string& rid, size_t first,
              const std::vector<std::string>& keys);
  void advance(const std::string& rid, const std::vector<uint32_t>& extra,
               int computed, int scheduled);
  Plan finish_step();
  void drop(const std::string& rid);
  uint64_t evictions() { return metadata_.evictions(); }

 private:
  struct Request {
    std::vector<std::string> keys;
    std::vector<uint32_t> pages;
    std::vector<ckv::Ticket> tickets;
    int local = 0, external = 0;
  };
  Op make(ckv::Ticket ticket, const Request& req, int block, int skip) const;
  int per_;
  std::unique_ptr<CpuBarrier> barrier_;
  ckv::Metadata metadata_;
  std::unordered_map<std::string, Request> requests_;
  bool grouped_;
  Plan plan_;
};
}  // namespace cascadekv
