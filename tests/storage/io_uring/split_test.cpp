// SPDX-License-Identifier: Apache-2.0
// Real TP1 -> TP2 metadata and sparse mappings, with controlled I/O failures.
#include "worker.h"
#include "ckv/io.h"
#include "ckv/profile.h"
#include "uring_mock.h"
#include <algorithm>
#include <cerrno>
#include <numeric>
#include <stdexcept>

using namespace cascadekv;
using fake_cuda::pins;
#define CHECK(x)                            \
  do {                                      \
    if (!(x)) throw std::runtime_error(#x); \
  } while (0)

enum class Io { Reject, Complete, Abort };
static std::atomic<Io> io{Io::Reject};
static std::atomic<bool> hold{false}, entered{false};
static std::vector<ckv_result> pending;
extern "C" int ckv_read(ckv_io_t*, uintptr_t, uint64_t, uint64_t, uint64_t,
                        uint64_t bytes, uint64_t* id) {
  entered = true;
  while (hold) std::this_thread::yield();
  if (io == Io::Reject) return -EIO;
  *id = pending.size() + 1;
  pending.push_back({*id, 0, bytes});
  return 0;
}
extern "C" int ckv_poll(ckv_io_t*, ckv_result* out, uint32_t limit,
                        WritePressure) {
  if (!pending.empty() && io == Io::Abort) return -EIO;
  CHECK(pending.size() <= limit);
  auto n = pending.size();
  std::copy(pending.begin(), pending.end(), out);
  pending.clear();
  return n;
}
extern "C" cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t,
                                         size_t, size_t, cudaMemcpyKind,
                                         cudaStream_t) {
  return cudaSuccess;
}

static std::vector<Op> acquire(Worker& worker,
                               const std::vector<std::string>& keys) {
  std::vector<Op> reads;
  for (auto t : worker.acquire(keys)) {
    CHECK(!t.stage && !t.flight);
    Op op{t.generation, t.slot, 0, {}, t.lease};
    std::iota(op.pages.begin(), op.pages.end(), 0);
    reads.push_back(op);
  }
  CHECK(reads.size() == keys.size());
  return reads;
}

template <class F>
static void expect_error(const char* reason, F run) {
  try {
    run();
  } catch (const std::runtime_error& e) {
    if (std::string(e.what()).find(reason) == std::string::npos) throw;
    return;
  }
  throw std::runtime_error("expected restore failure");
}

static void fail(Worker& worker, const std::vector<std::string>& keys,
                 const char* reason) {
  auto reads = acquire(worker, keys);
  expect_error(reason, [&] { worker.restore(reads); });
}

static void test_async(Worker& w) {
  const int initial = pins;
  io = Io::Abort;
  w.submit(acquire(w, {"a"}), {{"test", 1}});
  expect_error("poll NVMe failed", [&] { w.wait_finished(); });
  expect_error("poll NVMe failed", [&] { w.flush(); });
  CHECK(pins == initial + 1);
}

static void test_sync(Worker& w) {
  const int initial = pins;
  // A malformed ticket must not hide the validation error or strand b.
  auto invalid = acquire(w, {"b"});
  invalid.insert(invalid.begin(), Op{1, 4, 0, {}, 1});
  expect_error("invalid cache op", [&] { w.restore(invalid); });

  // Even if the server rejects cleanup, preserve the local error.
  auto tickets = w.acquire({"b"});
  auto t = tickets.at(0);
  Op stale{t.generation + 1, t.slot, kBlock, {}, t.lease};
  expect_error("invalid cache op", [&] { w.restore({stale}); });
  w.release(tickets);

  // Reject the second registration. Both extents must be reusable.
  fake_cuda::pin_limit = initial + 1;
  fail(w, {"a", "b"}, "pin shared read");
  CHECK(pins == initial);
  fake_cuda::pin_limit = -1;
  fail(w, {"a", "b"}, "restore failed");
  CHECK(pins == initial);

  // A failed second borrower must leave the first borrower's pin intact.
  hold = true;
  entered = false;
  std::thread other([&] { fail(w, {"a"}, "restore failed"); });
  while (!entered) std::this_thread::yield();
  fake_cuda::pin_limit = initial + 1;
  fail(w, {"a", "b"}, "pin shared read");
  CHECK(pins == initial + 1);
  hold = false;
  other.join();
  CHECK(pins == initial);

  // On both paths keep the failed pin and release its neighbour.
  fake_cuda::pin_limit = -1;
  fake_cuda::fail_unpin_at = initial + 2;
  fail(w, {"c", "b"}, "restore failed");
  CHECK(pins == initial + 1);
  io = Io::Complete;
  fake_cuda::fail_unpin_at = initial + 2;
  fail(w, {"b", "d"}, "unpin shared read");
  CHECK(pins == initial + 2);

  // The poller died with an outstanding read. Keep the pin until shutdown.
  io = Io::Abort;
  fail(w, {"a"}, "poll NVMe failed");
  CHECK(pins == initial + 3);
  fail(w, {"b"}, "poll NVMe failed");
  CHECK(pins == initial + 3);

  // Only b can be evicted. The other mappings are unsafe to recycle.
  w.reserve({"e", "f", "g", "h"});
  CHECK(w.probe({"a", "c", "d"}) == 3 && !w.probe({"b"}));
}

int main(int argc, char** argv) {
  CHECK(argc == 4);
  const std::string phase = argv[3];
  if (phase == "seed") {
    ckv::Metadata writer(argv[2], argv[1], "writer", "split", 0, 1, 4);
    writer.commit_batch(writer.reserve({"a", "b", "c", "d"}));
    return 0;
  }
  {
    const auto cfg = ckv::Profile::load(argv[1]);
    std::vector<char> gpu(cfg.block_bytes);
    Worker w({0,
              2,
              0,
              16,
              int(cfg.layers),
              int(cfg.row_bytes()),
              16,
              4,
              2 * cfg.block_bytes,
              argv[1],
              "reader",
              {uintptr_t(gpu.data())},
              phase == "async",
              argv[2],
              "split"});
    if (phase == "async")
      test_async(w);
    else
      test_sync(w);
  }
  CHECK(pins == 0);
}
