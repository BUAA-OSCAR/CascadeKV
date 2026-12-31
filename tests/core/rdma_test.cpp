// SPDX-License-Identifier: Apache-2.0
// Run the actual RDMA planner and executor with host memory and a delayed CQ.
#include "cuda/rdma.h"
#include "cuda/rdma_verbs.h"
#include "cuda/mla.h"
#include "uring_mock.h"
#include <array>
#include <numeric>
#include <stdexcept>

using namespace cascadekv;
using namespace cascadekv::device;
using namespace cascadekv::device::verbs;
#define CHECK(x)                            \
  do {                                      \
    if (!(x)) throw std::runtime_error(#x); \
  } while (0)

namespace cascadekv::device::verbs {
static int posts, published, stopped;
static bool inject;
Mr host_mr(ibv_pd*, void* addr, size_t size) {
  Mr mr(new ibv_mr{}, [](ibv_mr* p) {
    delete p;
    return 0;
  });
  mr->addr = addr;
  mr->length = size;
  return mr;
}
Mr gpu_mr(ibv_pd* pd, uint64_t addr, size_t size) {
  return host_mr(pd, reinterpret_cast<void*>(addr), size);
}
void probe(Loopback&, VectorRead&) {}
void Loopback::open(const std::string&) {
  limit = 2;
  qp[0] = reinterpret_cast<ibv_qp*>(this);
}
Loopback::~Loopback() = default;
void Loopback::stop() {
  ++stopped;
}
int Loopback::poll() {
  if (++polls % 2) return 0;
  done = issued;
  return 1;
}
void Loopback::wait(Fence f) {
  done = f;
}
void VectorRead::flush() {
  if (!count) return;
  ++posts;
  link.issued.seq[0] += count;
  if (inject) throw std::runtime_error("injected partial post");
  count = 0;
}
void VectorRead::visible() {
  ++published;
}
void VectorRead::finish() {
  flush();
}
}  // namespace cascadekv::device::verbs

static size_t copied;
extern "C" cudaError_t cudaMemcpy2DAsync(void*, size_t dp, const void*,
                                         size_t sp, size_t w, size_t h,
                                         cudaMemcpyKind, cudaStream_t) {
  CHECK(dp != sp && w == std::min(dp, sp));
  copied += w * h;
  return cudaSuccess;
}

int main() {
  Loopback link;
  link.limit = 2;
  VectorRead read{link};
  read.append(0, 1, 0, 1, 32);
  read.append(32, 1, 64, 1, 32);
  CHECK(read.count == 1 && read.requests[0].num_sge == 2);
  read.append(64, 1, 128, 1, 32);
  CHECK(read.count == 2);
  read.append(128, 1, 256, 1, (512 << 10) + 1);
  CHECK(read.count == 4 && read.requests[3].sg_list->length == 1);
  for (int i = 4; i <= kDepth; ++i) read.append(i * 8, 1, 0, 1, 1);
  CHECK(posts == 1 && read.count == 1 && !link.fits(1));
  link.done.seq[0] = 4;
  CHECK(link.fits(4) && !link.fits(5) && !link.complete(link.issued));

  Geometry g{};
  g.layers = 1;
  g.width = g.page = g.blocks = 16;
  g.mla = true;
  std::array<char, 16384> host{}, gpu{};
  g.pools = {uintptr_t(gpu.data())};
  Layout layout{};
  layout.mla = true;
  layout.rdma_qd = 4;
  std::array<int64_t, 256> a{}, b{};
  std::iota(a.begin(), a.end(), 0);
  b = a;
  // Shard expansion and contraction must bypass the NIC. Same-shard
  // requests, including staging hits, still use vector reads.
  Geometry gqa = g;
  gqa.mla = false;
  Layout packed{};
  packed.shards = 2;
  auto dma = open_rdma(gqa, packed, {{host.data(), host.size()}});
  for (unsigned writer : {0u, 1u, 2u, 8u}) {
    posts = copied = 0;
    TransferBlock block{host.data(), a.data(), 256, 0, 0, writer};
    TransferRange range{0, 8192};
    CHECK(!rdma_restore(*dma, &block, &range, 1, nullptr));
    bool cross = writer == 1 || writer == 8;
    CHECK(copied == (cross ? range.bytes : 0) && (posts > 0) == !cross);
  }
  enum Case { Alias, Dependency, Failure };
  for (auto test : {Alias, Dependency, Failure}) {
    inject = test == Failure;
    posts = published = stopped = 0;
    Transfer transfer{};
    transfer.rdma = open_rdma(g, layout, {{host.data(), host.size()}});
    struct Run {
      TransferJob jobs[3];
      int taken = 0, retired = 0;
      int size = 3;
    } run;
    for (int i = 0; i < 3; ++i)
      run.jobs[i] = {&run,
                     {host.data(), i ? b.data() : a.data(), 256, 0, 0},
                     {uint64_t(i == 2 ? 2048 : 0), 2048}};
    // Disjoint chunks would normally share one post. Only the second
    // depends on the producer, so the first must post before the wait.
    static int waits;
    if (test == Dependency) {
      run.size = 2;
      run.jobs[1] = run.jobs[2];
      run.jobs[0].block.slots = b.data();
      run.jobs[1].ready = reinterpret_cast<Event>(&waits);
      fake_cuda::on_wait = [](Stream, Event event) {
        CHECK(event == reinterpret_cast<Event>(&waits) && posts == 1);
        ++waits;
      };
    }
    auto take = [](void* owner, TransferJob& job, bool) {
      auto& r = *static_cast<Run*>(owner);
      if (r.taken == r.size) return false;
      job = r.jobs[r.taken++];
      return true;
    };
    auto complete = [](const TransferJob& job, int64_t, int rc) {
      auto& r = *static_cast<Run*>(job.token);
      // The second map aliases the first, but its own chunks may coalesce.
      if (inject)
        CHECK(rc && stopped);
      else if (r.size == 2)
        CHECK(!rc && (!r.retired || (posts == 2 && waits == 1)));
      else
        CHECK(!rc && posts == (r.retired ? 2 : 1) && published == posts);
      ++r.retired;
    };
    rdma_run(transfer, nullptr, {&run, take, complete});
    fake_cuda::on_wait = nullptr;
    CHECK(run.retired == run.size && run.taken == run.size &&
          stopped == int(inject));
  }
}
