// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <infiniband/verbs.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>

namespace cascadekv::device::verbs {
constexpr int kDepth = 128;
constexpr int kSegments = 30;
using Mr = std::unique_ptr<ibv_mr, decltype(&ibv_dereg_mr)>;
Mr host_mr(ibv_pd*, void*, size_t);
Mr gpu_mr(ibv_pd*, uint64_t, size_t);

// Both endpoints live in this process and use the same local IB port.
struct Loopback {
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  ibv_cq* cq = nullptr;
  ibv_qp* qp[2]{};
  int limit = 0;

  void stop();
  ~Loopback();
  void open(const std::string& name);

  // Each RC queue is ordered. A signaled tail acknowledges its whole chain.
  struct Fence {
    uint64_t seq[2]{};
  };
  Fence issued{}, done{};
  uint64_t polls = 0, empty_polls = 0, reads = 0, notifications = 0;

  bool complete(Fence f) const {
    return done.seq[0] >= f.seq[0] && done.seq[1] >= f.seq[1];
  }

  bool fits(int count) const {
    return issued.seq[0] - done.seq[0] + issued.seq[1] - done.seq[1] + count <=
           kDepth;
  }
  int poll();
  void wait(Fence);
  void post(ibv_send_wr*, int count);
};

// A discontinuity in the CPU source starts a new read. Disjoint HBM targets
// of one contiguous source share a WQE up to the device's scatter limit.
struct VectorRead {
  Loopback& link;
  ibv_send_wr requests[kDepth]{};
  ibv_sge entries[kDepth][kSegments]{};
  uint64_t next = 0;
  int count = 0;
  void append(uint64_t src, uint32_t rkey, uint64_t dst, uint32_t lkey,
              size_t n) {
    constexpr size_t max_read = 512 * 1024;
    while (n) {
      if (!count || next != src || requests[count - 1].num_sge == link.limit ||
          requests[count - 1].wr.rdma.rkey != rkey ||
          src - requests[count - 1].wr.rdma.remote_addr == max_read) {
        if (count == kDepth) flush();
        auto& w = requests[count];
        w.opcode = IBV_WR_RDMA_READ;
        w.sg_list = entries[count++];
        w.num_sge = 0;
        w.wr.rdma.remote_addr = src;
        w.wr.rdma.rkey = rkey;
        w.send_flags = 0;
      }
      auto& w = requests[count - 1];
      size_t len = std::min(n, max_read - size_t(src - w.wr.rdma.remote_addr));
      w.sg_list[w.num_sge++] = {dst, uint32_t(len), lkey};
      src += len;
      next = src;
      dst += len;
      n -= len;
    }
  }
  void flush();
  static void visible();
  void finish();
};

void probe(Loopback&, VectorRead&);
}  // namespace cascadekv::device::verbs
