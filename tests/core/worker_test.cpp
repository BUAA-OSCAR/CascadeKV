// SPDX-License-Identifier: Apache-2.0
// A complete save, writeback, eviction and reload using host buffers.
#include "worker.h"
#include "test_pool.h"

#include <cuda_runtime_api.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

#include "gpu/mla.h"
#include "cuda/backend.h"
#include "cuda/plane_dma.h"
#include "fake_cuda.h"
#include "ckv/io.h"

using namespace cascadekv;
constexpr size_t block = 8ull << 20;
static std::atomic<bool> hold_dma{false};
extern "C" cudaError_t cudaEventQuery(cudaEvent_t) {
  return hold_dma ? cudaErrorNotReady : cudaSuccess;
}
static std::vector<std::pair<cudaStream_t, cudaEvent_t>> waits;
extern "C" cudaError_t cudaStreamWaitEvent(cudaStream_t stream,
                                           cudaEvent_t event, unsigned) {
  static std::mutex lock;
  std::lock_guard guard(lock);
  waits.emplace_back(stream, event);
  return cudaSuccess;
}
extern "C" cudaError_t cudaMalloc(void** out, size_t bytes) {
  *out = std::malloc(bytes);
  return *out ? cudaSuccess : cudaErrorMemoryAllocation;
}
extern "C" cudaError_t cudaFree(void* p) {
  std::free(p);
  return cudaSuccess;
}
static unsigned read_qd = 4;
static size_t chunk_bytes = block / 2;
static int snapshots = 0;
static std::atomic<size_t> peak_reads{0}, peak_writes{0};
int GatherSnapshot(const uint64_t* pools, bool mla, int layers, int width,
                   int page, const uint32_t* pages, void* output,
                   cudaStream_t) {
  ++snapshots;
  auto* dst = static_cast<char*>(output);
  size_t stride = page * width * (mla ? 1 : layers * 2);
  for (int layer = 0; layer < (mla ? layers : 1); ++layer) {
    auto* src = reinterpret_cast<const char*>(pools[layer]);
    for (int i = 0; i < kBlock / page; ++i) {
      std::memcpy(dst, src + pages[i] * stride, stride);
      dst += stride;
    }
  }
  return cudaSuccess;
}

// The snapshot dependency test uses chunks aligned to whole MLA rows.
int ScatterMla(const uint64_t* pools, MlaBlock* jobs, int64_t count, int64_t,
               int64_t width, int, void*, void*, int64_t,
               const MlaRange* ranges) {
  for (int i = 0; i < count; ++i) {
    auto& job = jobs[i];
    auto [offset, bytes] = ranges[i];
    if (offset % width || bytes % width) return cudaErrorInvalidValue;
    for (auto pos = offset; pos < offset + bytes; pos += width) {
      auto row = pos / width;
      int token = row % job.tokens;
      if (token < job.skip) continue;
      auto* dst = reinterpret_cast<char*>(pools[row / job.tokens]);
      std::memcpy(dst + job.slots[token] * width,
                  static_cast<const char*>(job.host) + pos, width);
    }
    job.copies = 1;
  }
  return cudaSuccess;
}
static bool joined_read = false;
static std::atomic<int> writes{0}, reads{0};
static std::atomic<bool> hold_read{false}, hold_write{false};
struct ckv_io {
  unsigned char* staging = nullptr;
  std::vector<unsigned char> window = std::vector<unsigned char>(2 * block);
  std::vector<unsigned char> storage = std::vector<unsigned char>(block);
  std::vector<ckv_result> completions;
  uint64_t serial = 0, held = 0, held_write = 0;

  int complete(uint64_t* id, uint64_t n) {
    *id = ++serial;
    completions.push_back({*id, 0, n});
    return 0;
  }
};

extern "C" uint64_t ckv_read_bytes(ckv_io_t*) {
  return 0;
}
extern "C" int ckv_maintain(ckv_io_t*) {
  return 0;
}
extern "C" int ckv_open(const char*, uint32_t, uint32_t, const char*,
                        ckv_io_t** c) {
  *c = new ckv_io;
  return 0;
}
extern "C" void ckv_close(ckv_io_t* c) {
  delete c;
}
extern "C" int ckv_get_layout(ckv_io_t* c, ckv_layout* m) {
  m->write_base = c->window.data();
  m->write_bytes = c->window.size();
  m->block_bytes = block;
  m->chunk_bytes = chunk_bytes;
  m->read_qd = read_qd;
  m->io_unit_size = 4096;
  m->capacity_bytes = 2 * block;
  return 0;
}
extern "C" int ckv_alloc(ckv_io_t* c, uint64_t bytes, void** base,
                         uint64_t* ref) {
  *ref = 1;
  *base = c->staging = new unsigned char[bytes];
  return 0;
}
extern "C" int ckv_free(ckv_io_t* c, uint64_t) {
  delete[] c->staging;
  return 0;
}
extern "C" int ckv_write(ckv_io_t* c, uintptr_t handle, uint64_t ref,
                         uint64_t offset, uint64_t pos, uint64_t bytes,
                         uint64_t* id) {
  handle = uint32_t(handle);
  if ((handle < 1 || handle > 2) || (ref != 1 && ref != CKV_WRITE_REGION) ||
      pos || offset % block || bytes != block)
    return -EINVAL;
  std::memcpy(
      c->storage.data(),
      (ref == CKV_WRITE_REGION ? c->window.data() : c->staging) + offset,
      block);
  ++writes;
  peak_writes = std::max(peak_writes.load(), c->completions.size() + 1);
  if (hold_write) c->held_write = c->serial + 1;
  return c->complete(id, block);
}
extern "C" int ckv_read(ckv_io_t* c, uintptr_t handle, uint64_t ref,
                        uint64_t offset, uint64_t pos, uint64_t bytes,
                        uint64_t* id) {
  handle = uint32_t(handle);
  if ((handle < 1 || handle > 2) || ref != 1 || pos != offset % block ||
      pos + bytes > block ||
      (bytes != block && bytes != std::min(chunk_bytes, block - pos)))
    return -EINVAL;
  std::memcpy(c->staging + offset, c->storage.data() + pos, bytes);
  int rc = c->complete(id, bytes);
  c->completions.back().joined = joined_read;
  peak_reads = std::max(peak_reads.load(), c->completions.size());
  if (hold_read) c->held = *id;
  ++reads;
  return rc;
}
extern "C" int ckv_poll(ckv_io_t* c, ckv_result* out, uint32_t limit,
                        WritePressure) {
  uint32_t n = 0;
  while (n < limit && !c->completions.empty()) {
    if (hold_read && c->completions.back().request_id == c->held) break;
    if (hold_write && c->completions.back().request_id == c->held_write) break;
    out[n++] = c->completions.back();
    c->completions.pop_back();
  }
  return n;
}

extern "C" cudaError_t cudaHostRegister(void*, size_t, unsigned) {
  return cudaSuccess;
}
extern "C" cudaError_t cudaHostUnregister(void*) {
  return cudaSuccess;
}
extern "C" cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) {
  *s = reinterpret_cast<cudaStream_t>(s);
  return cudaSuccess;
}
extern "C" cudaError_t cudaDeviceGetStreamPriorityRange(int* low, int* high) {
  if (low) *low = 0;
  if (high) *high = -1;
  return cudaSuccess;
}
extern "C" cudaError_t cudaStreamCreateWithPriority(cudaStream_t* s, unsigned flags,
                                                     int priority) {
  if (priority != -1) return cudaErrorInvalidValue;
  return cudaStreamCreateWithFlags(s, flags);
}
extern "C" cudaError_t cudaStreamGetPriority(cudaStream_t, int* priority) {
  *priority = -1;
  return cudaSuccess;
}
extern "C" cudaError_t cudaStreamDestroy(cudaStream_t) {
  return cudaSuccess;
}
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t) {
  return cudaSuccess;
}
extern "C" cudaError_t cudaMemcpyBatchAsync(void* const* dsts,
                                            const void* const* srcs,
                                            const size_t* sizes, size_t count,
                                            cudaMemcpyAttributes*, size_t*,
                                            size_t, cudaStream_t) {
  for (size_t i = 0; i < count; ++i) std::memcpy(dsts[i], srcs[i], sizes[i]);
  return cudaSuccess;
}

#define CHECK(expr)                               \
  do {                                            \
    if (!(expr)) throw std::runtime_error(#expr); \
  } while (false)

bool ready(ckv::Metadata& observer, const std::string& key,
           bool staged = false) {
  auto hits = observer.acquire({key});
  if (hits.empty()) return false;
  observer.cancel(hits);
  return bool(hits.front().stage) == staged;
}
Op operation(ckv::Ticket t, uint32_t page = 0) {
  Op op{t.generation, t.slot, 0, {}, t.lease, t.flight, t.stage};
  std::iota(op.pages.begin(), op.pages.end(), page);
  return op;
}
void exercise(bool async, unsigned qd) {
  snapshots = writes = reads = 0;
  peak_reads = 0;
  read_qd = qd;
  using namespace std::chrono_literals;
  auto path = "test-worker-" + std::to_string(getpid());
  TestPool pool(1, 1);
  auto observer = pool.client("observer", -1);
  Index index(path, 1, 1, 16, async, pool.cfg, pool.socket, "test");
  std::vector<uint32_t> pages(17);
  std::iota(pages.begin(), pages.end(), 0);
  std::vector<unsigned char> gpu(block);
  Worker worker({0,
                 1,
                 0,
                 16,
                 16,
                 1024,
                 16,
                 1,
                 block,
                 pool.cfg,
                 path,
                 {uintptr_t(gpu.data())},
                 async,
                 pool.socket,
                 "test"});
  for (int version = 1; version <= 2; ++version) {
    std::string key = std::to_string(version);
    CHECK(index.lookup("save", {key}, 257, 0) == 0);
    index.allocate("save", pages, 0);
    index.advance("save", {}, 0, 257);
    std::fill(gpu.begin(), gpu.end(), version);
    waits.clear();
    auto saves = index.finish_step().writes;
    // Force the private staging fallback to measure physical read depth.
    saves.at(0).stage = 0;
    worker.save(saves, version == 1 ? 1 : 0);
    if (async) {
      CHECK(waits.size() == 2);
    } else {
      // The outbound copy and both H2D streams wait for the same gather.
      CHECK(waits.size() == 4);
      CHECK(waits[1].second == waits[2].second &&
            waits[1].second == waits[3].second);
      CHECK(waits[2].first != waits[3].first);
    }
    std::fill(gpu.begin(), gpu.end(), 0);
    if (version == 1) {
      // The queue must flush a lone write on its own, even with no more calls.
      auto deadline = std::chrono::steady_clock::now() + 2s;
      while (!ready(observer, key) &&
             std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(1ms);
    } else
      worker.flush();
    CHECK(index.lookup("read", {key}, 257, 0) == 256);
    index.allocate("read", pages, 256);
    auto plan = index.finish_step();
    if (!async) {
      CHECK(plan.groups.empty());
      worker.restore(plan.reads);
    } else {
      CHECK(plan.groups.size() == 1);
      worker.submit(plan.reads, plan.groups);
      auto deadline = std::chrono::steady_clock::now() + 2s;
      std::vector<std::string> ids;
      while (ids.empty() && std::chrono::steady_clock::now() < deadline) {
        ids = worker.finished();
        std::this_thread::yield();
      }
      CHECK(ids == std::vector<std::string>{"read"});
      CHECK(worker.finished().empty());
    }
    CHECK(std::all_of(gpu.begin(), gpu.end(),
                      [&](auto v) { return v == version; }));
  }
  CHECK(snapshots == 2);
  CHECK(writes == 2 && index.evictions() == 1);
  CHECK(reads == 4);
  CHECK(peak_reads == std::min(qd, 2u));
}

// A multi-block request can use the full queue, even with one reader.
void io_depth() {
  read_qd = 4;
  using namespace std::chrono_literals;
  auto path = "test-depth-" + std::to_string(getpid());
  TestPool pool(2, 1);
  auto scheduler = pool.client(path, -1);
  std::vector<unsigned char> gpu(4 * block, 9);
  auto tickets = scheduler.reserve({"a", "b"});
  auto read = [&](int n) {
    std::vector<Op> ops;
    for (int i = 0; i < n; ++i)
      ops.push_back(operation(scheduler.acquire({"a"}).at(0), 16 * i));
    return ops;
  };
  Worker worker({0,
                 1,
                 0,
                 16,
                 16,
                 1024,
                 64,
                 2,
                 4 * block,
                 pool.cfg,
                 path,
                 {uintptr_t(gpu.data())},
                 true,
                 pool.socket,
                 "test"});
  peak_writes = 0;
  // The depth test needs committed blocks on SSD, not host hits.
  for (auto& t : tickets) t.stage = 0;
  Worker::WriteFence done;
  worker.save({operation(tickets.at(0)), operation(tickets.at(1), 16)}, 0,
              &done);
  worker.flush();
  CHECK(peak_writes == 2 && worker.ready(done));
  CHECK(scheduler.probe({"a", "b"}) == 2);
  std::fill(gpu.begin(), gpu.end(), 0);
  peak_reads = 0;
  // A caller can submit on another GPU's thread. Stream zero is valid.
  fake_cuda::device = 1;
  waits.clear();
  worker.submit(read(2), {{"single", 2}}, 0);
  worker.flush();
  CHECK(fake_cuda::device == 0 && !waits.empty());
  CHECK(peak_reads == 4);
  reads = 0;
  peak_reads = 0;
  hold_read = true;
  auto ops = read(4);
  worker.submit(ops, {{"a", 2}, {"b", 2}});
  auto deadline = std::chrono::steady_clock::now() + 2s;
  while (peak_reads < read_qd && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(1ms);
  hold_read = false;
  worker.flush();
  CHECK(peak_reads == read_qd && reads == 8);
  CHECK(std::all_of(gpu.begin(), gpu.end(), [](auto v) { return v == 9; }));
}

// Two ranks, more requests than readers and fewer staging slots than readers.
// A delayed peer must not deadlock or overwrite any outstanding GPU pages.
void grouped(bool async) {
  constexpr int n = 9;
  auto path = "test-group-" + std::to_string(getpid());
  TestPool pool(1, 2);
  Index index(path, 1, 2, 16, async, pool.cfg, pool.socket, "test");
  std::vector<uint32_t> pages(17);
  std::iota(pages.begin(), pages.end(), 0);
  std::vector<unsigned char> gpu[2];
  std::unique_ptr<Worker> worker[2];
  CHECK(index.lookup("save", {"K"}, 257, 0) == 0);
  index.allocate("save", pages, 0);
  index.advance("save", {}, 0, 257);
  auto writes = index.finish_step().writes;
  reads = 0;
  for (int r : {0, 1}) {
    gpu[r].resize(n * block, r + 1);
    worker[r] = std::make_unique<Worker>(Geometry{r,
                                                  2,
                                                  0,
                                                  16,
                                                  16,
                                                  1024,
                                                  n * 16,
                                                  1,
                                                  3 * block,
                                                  pool.cfg,
                                                  path,
                                                  {uintptr_t(gpu[r].data())},
                                                  async,
                                                  pool.socket,
                                                  "test"});
    // Exercise shared staging for sync and physical reads for async.
    if (async) writes.at(0).stage = 0;
    worker[r]->save(writes, 0);
    worker[r]->flush();
    std::fill(gpu[r].begin(), gpu[r].end(), 0);
  }
  for (int i = 0; i < n; ++i) {
    auto id = std::to_string(i);
    CHECK(index.lookup(id, {"K"}, 257, 0) == 256);
    std::iota(pages.begin(), pages.end(), i * 16);
    index.allocate(id, pages, 256);
  }
  auto plan = index.finish_step();
  auto run = [&](int r) {
    if (async)
      worker[r]->submit(plan.reads, plan.groups);
    else
      worker[r]->restore(plan.reads);
    worker[r]->flush();
    auto ids = worker[r]->finished();
    CHECK(ids.size() == (async ? n : 0));
    CHECK(std::all_of(gpu[r].begin(), gpu[r].end(),
                      [&](auto byte) { return byte == r + 1; }));
  };
  std::thread peer(run, 1);
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  run(0);
  peer.join();
  CHECK(reads == (async ? 4 * n : 0));
}

// Hold one SSD read through the idle flush. A normal write should wait
// for the read, but the oldest write must still progress after its deadline.
void read_priority(bool expire) {
  using namespace std::chrono_literals;
  auto path = "test-priority-" + std::to_string(getpid());
  TestPool pool(2, 1);
  auto scheduler = pool.client(path, -1);
  std::vector<unsigned char> gpu(2 * block, 1);
  auto writes = scheduler.reserve({"a", "b"});
  // Exercise physical SSD contention with private write buffers.
  for (auto& t : writes) t.stage = 0;
  auto a = operation(writes.at(0)), b = operation(writes.at(1), 16);
  auto prefix = path + "-io";
  auto csv = prefix + ".0.csv";
  CHECK(setenv("CASCADEKV_IO_TRACE", prefix.c_str(), 1) == 0);
  {
    Worker worker({0,
                   1,
                   0,
                   16,
                   16,
                   1024,
                   32,
                   2,
                   4 * block,
                   pool.cfg,
                   path,
                   {uintptr_t(gpu.data())},
                   true,
                   pool.socket,
                   "test"});
    unsetenv("CASCADEKV_IO_TRACE");
    worker.save({a}, 0);
    worker.flush();
    auto wait = [](auto ready) {
      auto limit = std::chrono::steady_clock::now() + 2s;
      while (!ready() && std::chrono::steady_clock::now() < limit)
        std::this_thread::sleep_for(1ms);
      CHECK(ready());
    };
    reads = 0;
    hold_read = true;
    worker.submit({operation(scheduler.acquire({"a"}).at(0))}, {{"test", 1}});
    wait([] { return reads.load() == 2; });
    worker.save({b}, 0);
    std::this_thread::sleep_for(40ms);
    bool deferred = !ready(scheduler, "b");
    if (expire) wait([&] { return ready(scheduler, "b"); });
    hold_read = false;
    worker.flush();
    CHECK(deferred && ready(scheduler, "b"));
  }
  std::ifstream input(csv);
  std::string line;
  int writes_seen = 0, reads_seen = 0, delays = 0;
  while (std::getline(input, line)) {
    writes_seen += line.rfind("W,", 0) == 0;
    reads_seen += line.rfind("R,", 0) == 0;
    delays += line.rfind("D,", 0) == 0;
  }
  CHECK(writes_seen == 2 && reads_seen == 2 && delays >= 1);
  CHECK(unlink(csv.c_str()) == 0);
}

// Even a pool with no spare slots must serve an in-flight staged key.
// Read the same key before and after commit with distinct GPU maps.
void staged_hit(bool async) {
  using namespace std::chrono_literals;
  auto path = "test-staged-" + std::to_string(getpid());
  TestPool pool(1, 1);
  auto scheduler = pool.client(path, -1);
  std::vector<unsigned char> gpu(2 * block, 7);
  auto a = operation(scheduler.reserve({"key"}).at(0));
  Worker worker({0,
                 1,
                 0,
                 16,
                 16,
                 1024,
                 32,
                 1,
                 block,
                 pool.cfg,
                 path,
                 {uintptr_t(gpu.data())},
                 async,
                 pool.socket,
                 "test"});
  reads = 0;
  hold_write = true;
  hold_dma = true;
  Worker::WriteFence fence;
  worker.save({a}, 0, &fence);
  std::fill(gpu.begin(), gpu.end(), 0);
  std::this_thread::sleep_for(3ms);
  CHECK(!ready(scheduler, "key", true));
  hold_dma = false;
  auto limit = std::chrono::steady_clock::now() + 2s;
  while (!ready(scheduler, "key", true))
    CHECK(std::chrono::steady_clock::now() < limit);
  CHECK(ready(scheduler, "key", true) && !ready(scheduler, "key"));
  auto load = [&](int page) {
    auto op = operation(scheduler.acquire({"key"}).at(0), page);
    if (!async) return worker.restore({op});
    worker.submit({op}, {{"staged", 1}});
    auto deadline = std::chrono::steady_clock::now() + 2s;
    while (worker.finished().empty())
      CHECK(std::chrono::steady_clock::now() < deadline);
  };
  load(0);
  load(16);
  CHECK(!worker.ready(fence));
  hold_write = false;
  worker.flush();
  CHECK(worker.ready(fence));
  CHECK(reads == 0 && ready(scheduler, "key", true));
  CHECK(std::all_of(gpu.begin(), gpu.end(), [](auto v) { return v == 7; }));
  std::fill(gpu.begin(), gpu.begin() + block, 0);
  load(0);
  CHECK(reads == 0);
  CHECK(std::all_of(gpu.begin(), gpu.end(), [](auto v) { return v == 7; }));
}

// Shared hits need no private slots, even with a single-slot worker.
void borrowed() {
  TestPool pool(2, 1);
  auto path = pool.root + "/borrowed";
  auto scheduler = pool.client(path, -1);
  std::vector<unsigned char> gpu(2 * block, 7);
  Worker worker({0,
                 1,
                 0,
                 16,
                 16,
                 1024,
                 32,
                 2,
                 block,
                 pool.cfg,
                 path,
                 {uintptr_t(gpu.data())},
                 false,
                 pool.socket,
                 "test"});
  auto saves = scheduler.reserve({"a", "b"});
  CHECK(saves[0].stage && saves[1].stage);
  worker.save({operation(saves[0]), operation(saves[1], 16)}, 0);
  worker.flush();
  auto hits = scheduler.acquire({"a", "b"});
  CHECK(hits.size() == 2 && hits[0].stage && hits[1].stage);
  std::fill(gpu.begin(), gpu.end(), 0);
  reads = 0;
  worker.restore({operation(hits[0]), operation(hits[1], 16)});
  worker.flush();
  auto next = scheduler.reserve({"c", "d"});
  CHECK(next.at(0).stage && next.at(1).stage && next[0].stage != next[1].stage);
  CHECK(!reads &&
        std::all_of(gpu.begin(), gpu.end(), [](auto v) { return v == 7; }));
}
// A single private slot must serve a whole prefix without early completion.
void windowed_restore() {
  TestPool pool(1, 1);
  auto path = pool.root + "/window";
  auto scheduler = pool.client(path, -1);
  std::vector<unsigned char> gpu(3 * block, 9);
  Worker worker({0,
                 1,
                 0,
                 16,
                 16,
                 1024,
                 48,
                 1,
                 block,
                 pool.cfg,
                 path,
                 {uintptr_t(gpu.data())},
                 true,
                 pool.socket,
                 "test"});
  auto save = scheduler.reserve({"a"}).at(0);
  save.stage = 0;
  worker.save({operation(save)}, 0);
  worker.flush();
  std::fill(gpu.begin(), gpu.end(), 0);
  std::vector<Op> ops;
  for (int i = 0; i < 3; ++i)
    ops.push_back(operation(scheduler.acquire({"a"}).at(0), 16 * i));
  reads = 0;
  worker.submit(ops, {{"prefix", 3}});
  worker.flush();
  CHECK(reads == 6);
  CHECK(worker.finished() == std::vector<std::string>{"prefix"});
  CHECK(worker.finished().empty());
  CHECK(std::all_of(gpu.begin(), gpu.end(), [](auto v) { return v == 9; }));
}

// Hold H2D completion while reusing the only SSD slot. The old data
// must remain available in private staging until the GPU fence retires.
void early_reuse() {
  using namespace std::chrono_literals;
  TestPool pool(1, 1);
  auto path = pool.root + "/early";
  auto scheduler = pool.client(path, -1);
  std::vector<unsigned char> gpu(block, 9);
  Worker worker({0,
                 1,
                 0,
                 16,
                 16,
                 1024,
                 16,
                 1,
                 block,
                 pool.cfg,
                 path,
                 {uintptr_t(gpu.data())},
                 true,
                 pool.socket,
                 "test"});
  auto save = scheduler.reserve({"a"}).at(0);
  save.stage = 0;
  worker.save({operation(save)}, 0);
  worker.flush();
  auto hit = scheduler.acquire({"a"}).at(0);
  CHECK(!hit.stage);
  std::fill(gpu.begin(), gpu.end(), 0);
  reads = 0;
  fake_cuda::waiting = false;
  fake_cuda::hold = true;
  struct Unblock {
    ~Unblock() { fake_cuda::hold = false; }
  } unblock;
  worker.submit({operation(hit)}, {{"one", 1}});
  auto deadline = std::chrono::steady_clock::now() + 2s;
  ckv::Ticket next;
  while (!next.generation && std::chrono::steady_clock::now() < deadline) {
    if (fake_cuda::waiting && reads == 2) next = scheduler.reserve({"b"}).at(0);
    std::this_thread::yield();
  }
  CHECK(next.generation > hit.generation && next.slot == hit.slot);
  CHECK(worker.finished().empty());
  fake_cuda::hold = false;
  worker.flush();
  CHECK(worker.finished() == std::vector<std::string>{"one"});
  CHECK(std::all_of(gpu.begin(), gpu.end(), [](auto v) { return v == 9; }));
}
// Concurrent senders share the rank endpoint. Both the SSD slot and
// the staging slot must be reusable immediately after an explicit flush.
void completions() {
  TestPool p(2, 1);
  auto sched = p.client("burst", -1);
  auto rank = p.client("burst", 0);
  auto a = sched.reserve({"host", "disk"});
  rank.publish(a.at(0).stage, a[0].generation);
  rank.commit(a[0]);
  rank.commit(a[1]);
  std::vector<ckv::Ticket> hits;
  for (int i = 0; i < 512; ++i) {
    auto pair = sched.acquire({"host", "disk"});
    CHECK(pair.size() == 2 && pair[0].stage && !pair[1].stage);
    hits.insert(hits.end(), pair.begin(), pair.end());
  }
  std::vector<std::thread> senders;
  for (size_t i = 0; i < 6; i++)
    senders.emplace_back([&, i] {
      for (size_t j = i; j < hits.size(); j += 6) {
        if (hits[j].stage)
          rank.buffer_done({hits[j]});
        else
          rank.read_done({hits[j]});
      }
    });
  for (int i = 0; i < 16; i++) rank.commit(a[0]);
  for (auto& t : senders) t.join();
  rank.flush();
  auto next = sched.reserve({"c", "d"});
  CHECK(next.at(0).stage && next.at(1).stage && next[0].stage != next[1].stage);
}
// One staging hit and one SSD block with a shorter final chunk.
void bandwidth_trace(const char* directory = nullptr, size_t size = 5 << 20,
                     bool follower = false) {
  TestPool pool(2, 1);
  std::string dir = directory ? directory : pool.root;
  auto scheduler = pool.client("bandwidth", -1);
  std::vector<unsigned char> gpu(2 * block, 7);
  CHECK(setenv("AE_BANDWIDTH_DIR", dir.c_str(), 1) == 0);
  chunk_bytes = size;
  joined_read = follower;
  Worker worker({0,
                 1,
                 0,
                 16,
                 16,
                 1024,
                 32,
                 2,
                 2 * block,
                 pool.cfg,
                 "bandwidth",
                 {uintptr_t(gpu.data())},
                 true,
                 pool.socket,
                 "test"});
  unsetenv("AE_BANDWIDTH_DIR");
  auto saves = scheduler.reserve({"host", "disk"});
  saves.at(1).stage = 0;
  worker.save({operation(saves.at(0)), operation(saves.at(1), 16)}, 0);
  worker.flush();
  auto hits = scheduler.acquire({"host", "disk"});
  CHECK(hits.at(0).stage && !hits.at(1).stage);
  reads = 0;
  worker.submit({operation(hits[0]), operation(hits[1], 16)}, {{"mixed", 2}});
  worker.flush();
  CHECK(reads == int(1 + (block - 1) / size));
  std::ifstream file(dir + "/rank-0.bin", std::ios::binary);
  for (size_t pos = 0; pos < block; pos += size) {
    size_t expected = std::min(size, block - pos);
    std::array<int64_t, 5> row;
    CHECK(file.read(reinterpret_cast<char*>(row.data()), sizeof(row)));
    auto [bytes, start, end, copy, done] = row;
    if (follower)
      CHECK(!bytes && !start && !end && 0 < copy && copy < done);
    else {
      CHECK(bytes == int64_t(expected));
      CHECK(0 < start && start < end && end <= copy && copy < done);
    }
  }
  CHECK(file.peek() == EOF);
  joined_read = false;
  chunk_bytes = block / 2;
}

// Check the packed bytes independently of the reverse copy. A symmetric
// layer or K/V permutation would otherwise pass a round trip unnoticed.
void separate_planes() {
  constexpr size_t width = 16, plane = width * kBlock, size = 4 * plane;
  std::vector<unsigned char> packed(size), gpu(2 * size);
  uint64_t ptrs[4], copies;
  int64_t slots[kBlock];
  std::iota(slots, slots + kBlock, kBlock);
  for (size_t i = 0; i < 4; ++i) {
    auto* base = gpu.data() + 2 * plane * i;
    ptrs[i] = uintptr_t(base);
    std::fill_n(base + plane, plane, i + 1);
  }
  CHECK(!device::transfer_planes<true>(ptrs, 2, kBlock, width, slots,
                                       packed.data(), 0, size, 0, 1, 1, 0,
                                       nullptr, copies));
  CHECK(copies == 4);
  for (size_t i = 0; i < size; ++i) CHECK(packed[i] == 1 + i / plane);

  std::fill(gpu.begin(), gpu.end(), 0);
  // Boundaries cut across both a row and a layer.
  constexpr size_t chunk = plane + 7;
  for (size_t i = 0; i < size; i += chunk)
    CHECK(!device::transfer_planes<false>(
        ptrs, 2, kBlock, width, slots, packed.data(), i,
        std::min(chunk, size - i), 1, 1, 1, 0, nullptr, copies));
  for (size_t i = 0; i < gpu.size(); ++i)
    CHECK(gpu[i] ==
          (i % (2 * plane) < plane + width ? 0 : 1 + i / (2 * plane)));
}

void mla_options() {
  TestPool pool(2, 1, true);
  Geometry g{};
  g.mla = true;
  g.ranks = 2;
  g.rank = 1;
  g.layers = 1;
  g.pools = {1};
  g.profile = pool.root + "/device.json";
  auto options = [&](const char* json) {
    std::ofstream(g.profile) << json;
    device::Layout layout;
    layout.init(g);
    return layout;
  };
  auto defaults = options("{}");
  CHECK(defaults.high_priority && !defaults.batch_dma);
  CHECK(!defaults.needs_device_fence());
  auto custom =
      options(R"({"mla_batch_dma":true,"mla_restore_high_priority":false})");
  CHECK(!custom.high_priority && custom.batch_dma);
  const char* pair = R"({"h2d_nics":["first","second"]})";
#ifndef CKV_RDMA
  try {
    options(pair);
    CHECK(false);
  } catch (const std::invalid_argument&) {
  }
#else
  auto rdma = options(pair);
  CHECK(rdma.needs_device_fence() && rdma.rdma_qd == 1);
  CHECK(options(R"({"h2d_nics":["a","b"],"h2d_rdma_qd":8})").rdma_qd == 8);
  CHECK(rdma.nic == "second" && !rdma.scratch && rdma.restore_streams() == 1);
#endif
  for (auto bad :
       {R"({"mla_batch_dma":1})", R"({"mla_restore_high_priority":"false"})",
        R"({"h2d_nics":["missing"]})", R"({"h2d_nics":["first",""]})",
        R"({"h2d_rdma_qd":4})", R"({"h2d_nics":["a","b"],"h2d_rdma_qd":3})",
        R"({"h2d_nics":["first",12]})"}) {
    try {
      options(bad);
      CHECK(false);
    } catch (const std::invalid_argument&) {
    }
  }

  g.mla = false;
  try {
    options(R"({"h2d_nics":["a","b"],"h2d_rdma_qd":4})");
    CHECK(false);
  } catch (const std::invalid_argument&) {
  }
  g.layout = DeviceLayout::SeparateKV;
  g.pools = {1, 2};
  CHECK(options("{}").nic.empty());
  try {
    options(pair);
    CHECK(false);
  } catch (const std::invalid_argument&) {
  }
}

void protect_overlapping_snapshot(bool mla, bool batch_dma = false) {
  TestPool pool(2, 1, mla, batch_dma);
  auto scheduler = pool.client("page-wait", -1);
  std::vector<unsigned char> gpu(3 * block, 7);
  const int layers = mla ? 32 : 16;
  std::vector<uint64_t> pools;
  for (int i = 0; i < (mla ? layers : 1); ++i)
    pools.push_back(uintptr_t(gpu.data() + i * gpu.size() / layers));
  Worker worker({0, 1, 0, 16, layers, 1024, 48, 2, 4 * block, pool.cfg,
                 "page-wait", pools, true, pool.socket, "test", 0, mla});
  auto t = scheduler.reserve({"a", "b"});
  worker.save({operation(t[0])}, 0);
  worker.flush();
  std::fill(gpu.begin(), gpu.end(), 0);
  waits.clear();
  hold_dma = true;
  worker.save({operation(t[1], 16)}, 0);
  CHECK(waits.size() == 2);
  const auto ready = waits.back().second;
  worker.submit({operation(scheduler.acquire({"a"}).at(0), 32)},
                {{"other", 1}});
  CHECK(waits.size() == 2);
  // Page 16 is already cached, so this restore only writes pages 1 through 15.
  auto skipped = operation(scheduler.acquire({"a"}).at(0));
  skipped.pages[0] = 16;
  skipped.skip = 16;
  worker.submit({skipped}, {{"skipped", 1}});
  CHECK(waits.size() == 2);
  // The last page alone overlaps the pending snapshot.
  auto collision = operation(scheduler.acquire({"a"}).at(0), 16);
  collision.skip = 240;
  worker.submit({collision}, {{"conflict", 1}});
  // Never enqueue snapshot protection on the default stream.
  // Only opt-in MLA batch DMA uses a single restore stream.
  CHECK(waits.size() == (batch_dma ? 3u : 4u));
  CHECK(waits[2].first && waits[2].second == ready);
  if (!batch_dma)
    CHECK(waits[3].first && waits[3].second == ready &&
          waits[2].first != waits[3].first);
  hold_dma = false;
  worker.flush();
  const size_t stride = gpu.size() / pools.size() / 48;
  for (auto pool : pools) {
    auto* data = reinterpret_cast<const unsigned char*>(pool);
    CHECK(data[16 * stride] == 0);  // Skipped page.
    CHECK(data[31 * stride] == 7 && data[32 * stride] == 7);
  }
}

void failed_save() {
  TestPool pool(2, 1);
  std::vector<unsigned char> gpu(block);
  Worker worker({0,
                 1,
                 0,
                 16,
                 16,
                 1024,
                 16,
                 2,
                 2 * block,
                 pool.cfg,
                 "failed-save",
                 {uintptr_t(gpu.data())},
                 false,
                 pool.socket,
                 "test"});
  auto first = operation({1, 0, 0});
  auto bad = operation({2, 0, 1}, 16);
  auto fails = [](auto fn) {
    try {
      fn();
    } catch (const std::out_of_range&) {
      return true;
    }
    return false;
  };
  CHECK(fails([&] { worker.save({first, bad}, 0); }));
  CHECK(fails([&] { worker.flush(); }));
  CHECK(fails([&] { worker.save({first}, 0); }));
}
int main(int argc, char** argv) {
  CHECK(argc == 2 || argc == 3);
  TestPool::executable = argv[1];
  if (argc == 3) {
    bandwidth_trace(argv[2]);
    return 0;
  }
  bandwidth_trace();
  bandwidth_trace(nullptr, 5 << 20, true);
  bandwidth_trace(nullptr, 128 << 10);  // 64 pieces in a single block.
  io_depth();
  failed_save();
  completions();
  separate_planes();
  mla_options();
  protect_overlapping_snapshot(false);
  protect_overlapping_snapshot(true);
  protect_overlapping_snapshot(true, true);
  borrowed();
  windowed_restore();
  early_reuse();
  staged_hit(false);
  staged_hit(true);
  read_priority(false);
  read_priority(true);
  grouped(false);
  grouped(true);
  for (bool async : {false, true}) {
    exercise(async, 4);
    exercise(async, 1);
  }
}
