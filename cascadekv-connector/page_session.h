// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "worker.h"

#include <cstring>
#include <deque>
#include <stdexcept>

namespace cascadekv {
// Page-oriented callers supply a complete physical destination per key. They
// need neither a scheduler-side request table nor incremental token counts.
class PageSession {
 public:
  explicit PageSession(const Geometry& g) : blocks_(g.blocks), worker(g) {
    if (g.page != kBlock || !g.async)
      throw std::invalid_argument(
          "page sessions require asynchronous 256-token pages");
  }

  size_t probe(const std::vector<std::string>& keys) {
    return worker.probe(keys);
  }

  bool prefetch(const std::string& id, const std::vector<std::string>& keys,
                const std::vector<uint32_t>& pages,
                std::optional<uint64_t> producer) {
    validate(keys.size(), pages);
    auto tickets = worker.acquire(keys);
    // Eviction or staging pressure may have shortened the earlier probe.
    if (tickets.size() != keys.size()) {
      worker.release(tickets);
      return false;
    }
    try {
      auto ops = bind(tickets, pages);
      worker.submit(std::move(ops), {{id, pages.size()}}, producer);
    } catch (...) {
      worker.release(tickets);
      throw;
    }
    return true;
  }

  // One reservation per TP group. Only this opaque ticket vector is shared.
  std::string reserve(const std::vector<std::string>& keys) {
    auto tickets = worker.reserve(keys);
    return {reinterpret_cast<const char*>(tickets.data()),
            tickets.size() * sizeof(ckv::Ticket)};
  }
  void offload(const std::string& plan, const std::vector<uint32_t>& pages,
               uint64_t stream) {
    if (plan.size() != pages.size() * sizeof(ckv::Ticket))
      throw std::invalid_argument("wrong write ticket count");
    validate(pages.size(), pages);
    std::vector<ckv::Ticket> tickets(pages.size());
    std::memcpy(tickets.data(), plan.data(), plan.size());
    auto ops = bind(tickets, pages);
    auto& batch = offloads_.emplace_back();
    batch.complete = ops.size() == pages.size();
    worker.save(ops, stream, &batch.fence);
  }

  // Commits may arrive out of order. Only acknowledge a contiguous prefix.
  size_t num_completed_offloads() {
    while (ready_ < offloads_.size() && worker.ready(offloads_[ready_].fence))
      ++ready_;
    return ready_;
  }
  bool pop_completed_offload() {
    if (!ready_) throw std::logic_error("no completed offload");
    bool complete = offloads_.front().complete;
    offloads_.pop_front();
    --ready_;
    return complete;
  }

  std::string wait_finished() { return worker.wait_finished(); }
  void reset() {
    worker.flush();
    offloads_.clear();
    ready_ = 0;
  }
  uint64_t read_bytes() const { return worker.read_bytes(); }

 private:
  struct Offload {
    Worker::WriteFence fence;
    bool complete;
  };
  // Stable addresses across pushes. Worker must drain before fence destruction.
  std::deque<Offload> offloads_;
  size_t ready_ = 0;
  uint32_t blocks_;
  Worker worker;
  void validate(size_t n, const std::vector<uint32_t>& pages) const {
    if (!n || n != pages.size() ||
        std::any_of(pages.begin(), pages.end(),
                    [&](uint32_t p) { return p >= blocks_; }))
      throw std::invalid_argument("invalid device pages");
  }
  static std::vector<Op> bind(const std::vector<ckv::Ticket>& tickets,
                              const std::vector<uint32_t>& pages) {
    std::vector<Op> ops;
    ops.reserve(tickets.size());
    for (size_t i = 0; i < tickets.size(); ++i)
      if (tickets[i].generation)
        ops.push_back(bind_pages(tickets[i], &pages[i], 1));
    return ops;
  }
};
}  // namespace cascadekv
