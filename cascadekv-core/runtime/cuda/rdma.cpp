// SPDX-License-Identifier: Apache-2.0
#include "rdma.h"
#include "../mla_layout.h"
#include "gpu/page_dma.h"
#include "rdma_verbs.h"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <vector>

namespace cascadekv::device {
using namespace verbs;

// One queue worker owns the SQ and CQ. All registrations live at least
// until the last read completion and retire before staging is unmapped.
struct Rdma {
  Loopback link;
  VectorRead read{link};
  Geometry g;
  int tp, rank;
  bool mla;
  int qd;
  std::vector<Mr> sources, targets;

  Rdma(const Geometry& geometry, const Layout& layout, HostBuffers buffers)
      : g(geometry),
        tp(layout.shards),
        rank(layout.shard),
        mla(layout.mla),
        qd(layout.rdma_qd) {
    link.open(layout.nic);
    try {
      probe(link, read);
    } catch (const std::exception& e) {
      throw std::runtime_error("GPU " + std::to_string(g.device) + " / " +
                               layout.nic + ": " + e.what());
    }
    size_t size =
        size_t(g.blocks) * g.page * g.width * (mla ? 1 : 2 * g.layers);
    for (auto addr : g.pools) targets.push_back(gpu_mr(link.pd, addr, size));
    for (auto [ptr, size] : buffers)
      if (size) sources.push_back(host_mr(link.pd, ptr, size));
    std::fprintf(
        stderr,
        "CascadeKV rank %d H2D=rdma NIC=%s GPU=%d max_sge=%d probe=passed\n",
        g.rank, layout.nic.c_str(), g.device, link.limit);
  }

  void restore(TransferBlock& b, TransferRange range, bool pipeline = false) {
    const size_t bytes = size_t(kBlock) * g.layers * g.width * (mla ? 1 : 2);
    if (!range.bytes || range.offset >= bytes ||
        range.bytes > bytes - range.offset)
      throw std::invalid_argument("invalid RDMA byte range");
    const auto base = uintptr_t(b.host);
    auto source =
        std::find_if(sources.begin(), sources.end(), [&](const Mr& mr) {
          return bytes <= mr->length &&
                 base - uintptr_t(mr->addr) <= mr->length - bytes;
        });
    if (source == sources.end())
      throw std::invalid_argument("unregistered H2D source");
    uint32_t key = (*source)->rkey;
    if (mla) {
      if (!pipeline && !valid_pages(b, g.page, g.blocks))
        throw std::invalid_argument("invalid MLA page map");
      plan_mla(b, range, g.width,
               [&](size_t layer, size_t dst, size_t src, size_t len) {
                 read.append(base + src, key, g.pools[layer] + dst,
                             targets[layer]->lkey, len);
               });
    } else {
      check(plan_pages(reinterpret_cast<void*>(g.pools.front()), b, range,
                       g.page, tp, rank, g.blocks, g.layers, g.width,
                       [&](void* dst, [[maybe_unused]] size_t dp,
                           const void* src, [[maybe_unused]] size_t sp,
                           size_t width, size_t height) {
                         assert(height == 1 || (dp == width && sp == width));
                         read.append(uintptr_t(src), key, uintptr_t(dst),
                                     targets.front()->lkey, width * height);
                         return 0;
                       }),
            "plan H2D pages");
    }
    if (pipeline)
      read.next = 0;
    else
      read.finish();
  }
};

bool rdma_pipelined(const Rdma& dma) {
  return dma.qd > 1;
}

// One owner drives both SQs and the shared CQ. Its window counts chunks,
// independently of how many descriptors are needed for each chunk.
void rdma_run(const Transfer& transfer, Stream stream, const JobQueue& queue) {
  auto& dma = *transfer.rdma;
  using namespace std::chrono;
  auto now = [] {
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch())
        .count();
  };
  struct Entry {
    TransferJob job;
    Loopback::Fence fence;
    int64_t posted;
  };
  struct Page {
    const int64_t* slots = nullptr;
    int refs = 0;
  };
  auto& link = dma.link;
  const int depth = dma.qd;
  // Reserve room for a following group while the first is in flight.
  const int group = std::min(kBatch, depth / 2);
  const int page = dma.g.page;
  Entry ring[16]{};
  // The tail [inflight, used) can be waiting on its destination pages.
  int head = 0, used = 0, inflight = 0;
  auto at = [&](int i) -> Entry& { return ring[(head + i) % depth]; };
  std::vector<Page> pages;
  // Chunks of one immutable block have disjoint byte ranges. Different
  // blocks targeting a common GPU page must retire in queue order.
  auto visit = [&](const TransferBlock& b, auto f) {
    for (int i = b.skip / page * page; i < b.tokens; i += page)
      if (!f(pages[b.slots[i] / page])) return false;
    return true;
  };
  TransferJob next{};
  Event event{};
  unsigned long chunks = 0, groups = 0, flushes = 0, blocked = 0;
  int peak = 0;
  int64_t busy = 0, area = 0, last = 0;
  auto account = [&](int64_t t) {
    if (inflight) {
      busy += t - last;
      area += (t - last) * inflight;
    }
    last = t;
  };
  try {
    pages.resize(dma.g.blocks);
    // Sleep on producer waits only after the NIC has drained.
    check(cudaEventCreateWithFlags(
              &event, cudaEventDisableTiming | cudaEventBlockingSync),
          "create RDMA destination event");
    for (;;) {
      if (inflight) {
        link.poll();
        int n = 0;
        while (n < inflight && link.complete(at(n).fence)) ++n;
        if (n) {
          // This call blocks until the writes are visible to the GPU.
          // A later model dependency on the stream does not gate retirement.
          VectorRead::visible();
          const auto end = now();
          ++flushes;
          account(end);
          for (int i = 0; i < n; ++i) {
            auto& job = at(i).job;
            visit(job.block, [](Page& p) {
              if (!--p.refs) p.slots = nullptr;
              return true;
            });
            queue.complete(job, end, 0);
          }
          head = (head + n) % depth;
          used -= n;
          inflight -= n;
        } else if (!(link.polls & 4095) &&
                   now() - at(0).posted > 3000000000LL) {
          throw std::runtime_error("H2D CQ timeout");
        }
      }

      const int first = inflight;
      const bool waiting = used > first;
      while (!waiting && used < depth && used - first < group) {
        if (!next.token) {
          if (!queue.take(queue.owner, next, !used)) break;
          if (next.first_chunk && !valid_pages(next.block, page, dma.g.blocks))
            throw std::invalid_argument("invalid MLA page map");
        }
        // Never attach the next request's dependency to an earlier group.
        if (next.ready && used != first) break;
        const auto& b = next.block;
        if (!visit(b, [&](Page& p) { return !p.refs || p.slots == b.slots; })) {
          ++blocked;
          break;
        }
        visit(b, [&](Page& p) {
          p.slots = b.slots;
          ++p.refs;
          return true;
        });
        at(used++).job = next;
        next.token = nullptr;
      }
      if (!used) break;
      if (first == used) {
        // Keep servicing the CQ when the next storage completion isn't ready.
        if (used == depth || next.token) link.wait(at(0).fence);
        continue;
      }
      if (!waiting) {
        auto start = now();
        for (int i = first; i < used; ++i) at(i).job.start = start;
        if (auto ready = at(first).job.ready)
          check(wait_on(stream, ready), "wait for device pages");
        check(record(event, stream), "record H2D destination");
      }
      // Poll earlier reads while the next group's stream dependencies run.
      int rc = inflight ? query(event) : wait(event);
      if (rc == pending) continue;
      check(rc, "wait for H2D destination");
      for (int i = first; i < used; ++i) {
        auto& job = at(i).job;
        dma.restore(job.block, job.range, true);
      }
      dma.read.flush();
      // Include stream dependencies in the H2D trace, but only time the
      // NIC after the work requests have actually been posted.
      const auto posted = now();
      for (int i = first; i < used; ++i) {
        at(i).fence = link.issued;
        at(i).posted = posted;
      }
      account(posted);
      inflight = used;
      ++groups;
      chunks += used - first;
      peak = std::max(peak, used);
    }
  } catch (const std::exception& e) {
    // Drain the device before releasing any source lease on partial submission.
    link.stop();
    std::fprintf(stderr, "CascadeKV RDMA H2D failed: %s\n", e.what());
    auto fail = [&](const TransferJob& job) {
      queue.complete(job, now(), cudaErrorUnknown);
    };
    for (int i = 0; i < used; ++i) fail(at(i).job);
    if (next.token) fail(next);
    while (queue.take(queue.owner, next, true)) fail(next);
  }
  if (event) destroy_event(event);
  std::fprintf(stderr,
               "CascadeKV RDMA qd=%d peak=%d mean=%.2f chunks=%lu groups=%lu "
               "wr=%lu polls=%lu cqe=%lu flushes=%lu hazards=%lu empty=%lu\n",
               depth, peak, busy ? double(area) / busy : 0.0, chunks, groups,
               link.reads, link.polls, link.notifications, flushes, blocked,
               link.empty_polls);
}

std::shared_ptr<Rdma> open_rdma(const Geometry& g, const Layout& layout,
                                HostBuffers buffers) {
  return std::make_shared<Rdma>(g, layout, buffers);
}

int rdma_restore(Rdma& dma, TransferBlock* blocks, const TransferRange* ranges,
                 int count, Stream stream) noexcept {
  if (!dma.link.qp[0]) return cudaErrorUnknown;
  try {
    // Either source or destination rows are strided when shards differ.
    // Keep those rectangles on CUDA and fence any trailing copies.
    bool wait_stream = true;
    for (int i = 0; i < count; ++i) {
      auto& b = blocks[i];
      if (!dma.mla && reshard(b, dma.tp)) {
        const auto& g = dma.g;
        check(restore_pages(reinterpret_cast<void*>(g.pools.front()), b,
                            ranges[i], g.page, dma.tp, dma.rank, g.blocks,
                            g.layers, g.width, g.device, stream),
              "restore sharded pages");
        wait_stream = true;
        continue;
      }
      // Respect model, snapshot and any prior CUDA copies in this batch.
      if (wait_stream) check(drain(stream), "wait for H2D destination");
      wait_stream = false;
      dma.restore(b, ranges[i]);
    }
    return cudaSuccess;
  } catch (const std::exception& e) {
    dma.link.stop();
    std::fprintf(stderr, "CascadeKV RDMA H2D failed: %s\n", e.what());
    return cudaErrorUnknown;
  }
}
}  // namespace cascadekv::device
