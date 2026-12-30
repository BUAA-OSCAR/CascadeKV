// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "block_plan.h"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cascadekv {
struct Plan {
  std::vector<Op> reads, writes;
  std::vector<ReadGroup> groups;
};

class Index {
 public:
  Index(std::string path, int capacity, int ranks, int page, bool async,
        const std::string& profile, const std::string& socket,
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
  ckv::Metadata metadata_;
  std::unordered_map<std::string, Request> requests_;
  bool async_;
  Plan plan_;
};
}  // namespace cascadekv
