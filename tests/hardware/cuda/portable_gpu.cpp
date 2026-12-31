// SPDX-License-Identifier: Apache-2.0
// Exercise real device kernels, metadata, shared staging, O_DIRECT and io_uring.
// Default: sequential ranks on one GPU. CKV_TEST_MULTI_GPU=1 launches a
// process per rank, round-robin over visible devices.
#include "worker.h"
#include "ckv/profile.h"
#include "api.h"
#include <cstdio>
#include <stdexcept>
#include <unistd.h>
#include <cstdlib>
#include <sys/wait.h>

using namespace cascadekv;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)

int main(int argc, char** argv) try {
  CHECK(argc == 5);
  const auto cfg = ckv::Profile::load(argv[1]);
  std::string phase = argv[3], key = argv[4];
  bool overflow = phase == "overflow";
  bool staged = phase == "staged";
  bool async = phase == "async";
  bool multi = async || phase == "multi";
  bool read = multi || staged || phase == "read" || phase == "skip" || overflow || phase == "bounded";
  bool mla = cfg.single_mla();
  int tp = cfg.ranks, layers = cfg.layers;
  int width = cfg.row_bytes();
  size_t bytes = cfg.block_bytes;
  auto engine = "cross-tp-" + std::to_string(getpid());
  ckv::Metadata index(argv[2], argv[1], engine, "portable-test", -1, tp, 4);
  if (phase == "bounded") {
    auto a = index.acquire({"a"});
    CHECK(cfg.staging.read_windows == 1 && a.size() == 1 && a[0].flight);
    auto joined = index.acquire({"a", key});
    CHECK(joined.size() == 1 && joined[0].flight == a[0].flight);
    index.cancel(a);
    CHECK(index.acquire({key}).empty());
    index.cancel(joined);
  }
  if (overflow) {
    auto held = index.acquire({"a"});
    CHECK(held.size() == 1 && held[0].flight && cfg.staging.read_windows == 1);
    // A full read pool ends the prefix. Retry after freeing its only slot.
    CHECK(index.acquire({key}).empty());
    index.cancel(held);
  }
  auto found = index.acquire({key});
  if (phase == "miss") {
    CHECK(found.empty());
    return 0;
  }
  CHECK(found.size() == size_t(read));
  auto ticket = read ? found.at(0) : index.reserve({key}).at(0);
  CHECK(ticket.generation && (!read || bool(ticket.stage) == staged));
  if (read && !staged)
    CHECK(bool(ticket.flight) == bool(cfg.staging.read_windows));
  Op op{ticket.generation, ticket.slot, phase == "skip" ? 37u : 0u,
        {}, ticket.lease, ticket.flight, ticket.stage};
  for (int i = 0; i < 16; ++i) op.pages[i] = (i * 7 + (read ? 5 : 1)) % 16;
  std::vector<Op> group{op};
  if (multi) {
    auto second = index.acquire({"a"}).at(0);
    CHECK(second.flight && second.flight != ticket.flight);
    Op next{second.generation, second.slot, 0, {}, second.lease, second.flight, second.stage};
    for (int j = 0; j < 16; ++j) next.pages[j] = 16 + op.pages[j];
    group.push_back(next);
  }
  const auto total = group.size() * bytes;
  // Independent byte oracle for NHD and layer-major MLA, with permuted
  // physical pages. Every plane, token and global head has its own pattern.
  bool parallel = phase != "partial" && std::getenv("CKV_TEST_MULTI_GPU");
  auto exercise = [&](int step) -> uint64_t {
    uint64_t physical = 0;
    int rank = step;
    std::vector<unsigned char> host(total, 0), result(total);
    for (int t = op.skip; t < 256; ++t) {
      int page = op.pages[t / 16];
      for (int p = 0; p < (mla ? layers : layers * 2); ++p) {
        size_t row = mla ? p * 256 * group.size() + page * 16 + t % 16
                         : (page * 2 * layers + p) * 16 + t % 16;
        for (int x = 0; x < width; ++x) {
          int global = x + int(cfg.shard(rank)) * width;
          host[row * width + x] =
              (p * 139 + t * 73 + global * 11 + (global >> 8) * 37 + key[0]) & 255;
          if (multi)
            host[(mla ? 256 * width : bytes) + row * width + x] =
                (p * 139 + t * 73 + global * 11 + (global >> 8) * 37 + 'a') &
                255;
        }
      }
    }
    // Replica writes must never replace the primary copy.
    if (!read && !cfg.writes(rank)) host[bytes - 1] ^= 1;
    int ordinal = 0;
    if (parallel) {
      int count = 0;
      CHECK(device::count(&count) == 0 && count > 0);
      ordinal = rank % count;
    }
    CHECK(device::select(ordinal) == 0);
    void* gpu = nullptr;
    CHECK(device::allocate(&gpu, total) == 0);
    std::vector<uint64_t> pools;
    for (int l = 0; l < (mla ? layers : 1); ++l)
      pools.push_back(uintptr_t(gpu) + l * width * 256 * group.size());
    {
      Worker w({rank, tp, ordinal, 16, layers, width, int(16 * group.size()), 4,
                bytes, argv[1], engine, pools, async, argv[2], "portable-test",
                0, mla});
      if (read) {
        CHECK(device::to_device(gpu, result.data(), total, nullptr) == 0);
        // Exercise the default producer stream (handle zero) without a host sync.
        std::optional<uint64_t> producer;
        if (w.needs_device_fence())
          producer = 0;
        else
          CHECK(device::drain(nullptr) == 0);
        if (async) {
          w.submit(group, {{key, group.size()}}, producer);
          std::vector<std::string> done;
          for (int i = 0; i < 10000 && done.empty(); ++i) {
            done = w.finished();
            if (done.empty()) usleep(1000);
          }
          CHECK(done.size() == 1 && done.front() == key);
        } else {
          w.restore(group, producer);
        }
        w.flush();
        physical += w.read_bytes();
        if (mla && tp == 2)
          std::fprintf(stderr, "MLA rank=%d physical=%lu%c", rank, physical, 10);
        CHECK(device::to_host(result.data(), gpu, total, nullptr) == 0);
        CHECK(device::drain(nullptr) == 0);
        CHECK(host == result);
      } else {
        CHECK(device::to_device(gpu, host.data(), bytes, nullptr) == 0);
        CHECK(device::drain(nullptr) == 0);
        w.save({op}, 0);
        w.flush();
        if (!parallel && cfg.shard(step) + 1 < cfg.shards())
          CHECK(index.acquire({key}).empty());
      }
    }
    CHECK(device::release(gpu) == 0);
    return physical;
  };
  uint64_t physical = 0;
  if (parallel) {
    // Fork before the parent initializes the device runtime. One process and one context per
    // rank, sharing only the same metadata service and file-backed staging.
    int fds[2];
    CHECK(pipe(fds) == 0);
    std::vector<pid_t> children;
    for (int rank = 0; rank < tp; ++rank) {
      auto child = fork();
      CHECK(child >= 0);
      if (!child) {
        close(fds[0]);
        auto n = exercise(rank);
        CHECK(::write(fds[1], &n, sizeof(n)) == sizeof(n));
        std::_Exit(0);
      }
      children.push_back(child);
    }
    close(fds[1]);
    for (auto pid : children) {
      int status;
      CHECK(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && !WEXITSTATUS(status));
      uint64_t n;
      CHECK(::read(fds[0], &n, sizeof(n)) == sizeof(n));
      physical += n;
    }
    close(fds[0]);
  } else {
    for (int step = 0; step < tp; ++step) {
      physical += exercise(step);
      if (phase == "partial") break;
    }
  }
  if (read) {
    CHECK(physical == (staged ? 0 : group.size() * cfg.disk_bytes()));
    std::printf("verified one logical read: %lu bytes\n", physical);
  }
  std::printf("PASS %s tp=%d key=%s rank_bytes=%zu chunk=%lu\n", argv[3], tp,
              argv[4], bytes, cfg.chunk_bytes());
} catch (const std::exception& e) {
  std::fprintf(stderr, "portable test: %s\n", e.what());
  return 1;
}
