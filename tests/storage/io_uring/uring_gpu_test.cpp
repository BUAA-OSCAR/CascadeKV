// SPDX-License-Identifier: Apache-2.0
// One process runs the scheduler and TP=1 worker. Use a separate ckv-meta.
#include "worker.h"
#include "api.h"
#include "ckv/profile.h"
#include <sys/wait.h>
#include <cstdio>
#include <chrono>
#include <thread>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <unistd.h>
#ifdef CKV_MOCK_GPU
#include "uring_mock.h"
#endif

using namespace cascadekv;
#define REQUIRE(x)                          \
  do {                                      \
    if (!(x)) throw std::runtime_error(#x); \
  } while (0)
int main(int argc, char** argv) try {
  REQUIRE(argc == 4 || (argc == 5 && std::string(argv[4]) == "--fork"));
  if (argc == 5) {
    // Loading offline measurements in the scheduler must not initialize a
    // device runtime. The child must be able to allocate without exec().
    auto profile = ckv::Profile::load(argv[1]);
    REQUIRE(profile.sizing.ssd_count);
    auto child = fork();
    REQUIRE(child >= 0);
    if (child) {
      int status = 0;
      REQUIRE(waitpid(child, &status, 0) == child);
      REQUIRE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
      std::printf("PASS offline profile before fork phase=%s\n", argv[3]);
      return 0;
    }
  }
  const std::string phase = argv[3];
  const bool recover = phase == "recover" || phase == "verify";
  const bool replaced = phase == "evict" || phase == "verify";
  const std::string engine = "uring-test-" + std::to_string(getpid());
  if (phase == "staged1" || phase == "staged2") {
    // Simulate rank 0 publishing an MLA block before writeback completes.
    const int tp = phase.back() - '0';
    auto client = [&](int rank) {
      return ckv::Metadata(argv[2], argv[1], engine, "mla", rank, tp, 4);
    };
    auto scheduler = client(-1);
    auto owner = client(0);
    auto write = scheduler.reserve({"prefix"}).at(0);
    REQUIRE(write.stage && scheduler.acquire({"prefix"}).empty());
    owner.publish(write.stage, write.generation);
    auto hits = scheduler.acquire({"prefix"});
    REQUIRE(hits.size() == 1 && hits[0].stage == write.stage &&
            !hits[0].flight);
    owner.commit(write);
    owner.release(hits);
    if (tp == 2) client(1).release(hits);
    auto retained = scheduler.acquire({"prefix"});
    REQUIRE(retained.at(0).stage == write.stage);
    scheduler.cancel(retained);
    return 0;
  }
  constexpr int blocks = 2;
  constexpr size_t size = blocks * (48ull << 20);
  std::vector<unsigned char> input(size), output(size);
  for (size_t i = 0; i < size; ++i)
    input[i] = static_cast<unsigned char>((i >> 17) ^ i ^ (i >> 23) ^
                                          (replaced ? 0x5a : 0));
#ifdef CKV_MOCK_GPU
  void* gpu = output.data();
#else
  void* gpu = nullptr;
  REQUIRE(device::select(0) == 0);
  REQUIRE(device::allocate(&gpu, size) == 0);
#endif
  {
    ckv::Metadata client(argv[2], argv[1], engine, "uring-test", -1, 1, 4);
    Worker w({0,
              1,
              0,
              16,
              48,
              2048,
              blocks * 16,
              4,
              size,
              argv[1],
              engine,
              {uintptr_t(gpu)},
              false,
              argv[2],
              "uring-test"});
    auto plan = [](const std::vector<ckv::Ticket>& tickets) {
      REQUIRE(tickets.size() == blocks);
      std::vector<Op> ops;
      for (auto t : tickets) {
        REQUIRE(t.generation);
        Op op{t.generation, t.slot, 0, {}, t.lease, t.flight, t.stage};
        for (int j = 0; j < 16; ++j)
          op.pages[j] = (17 * (ops.size() * 16 + j) + 1) % (blocks * 16);
        ops.push_back(op);
      }
      return ops;
    };
    std::vector<std::string> keys{"block-a", "block-b"};
    if (replaced) keys = {"new-a", "new-b"};
    if (!recover) {
      if (replaced) {
        // Fill the free slots first, so both old mappings must be retired.
        auto fill = plan(client.reserve({"fill-a", "fill-b"}));
        for (auto& op : fill) op.stage = 0;
#ifdef CKV_MOCK_GPU
        std::memset(gpu, 0, size);
#else
        REQUIRE(device::to_device(gpu, output.data(), size, nullptr) == 0);
        REQUIRE(device::drain(nullptr) == 0);
#endif
        w.save(fill, 0);
        w.flush();
      }
      std::vector<ckv::Ticket> tickets;
      for (const auto& key : keys) {
        for (int retry = 0; retry < 500; ++retry) {
          auto t = client.reserve({key}).at(0);
          if (t.generation) {
            tickets.push_back(t);
            break;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
      }
      auto writes = plan(tickets);
      if (replaced) REQUIRE(client.evictions() >= 2);
      // Force one private write and one published staging hit.
      writes[0].stage = 0;
      REQUIRE(writes[1].stage != 0);
#ifdef CKV_MOCK_GPU
      std::memcpy(gpu, input.data(), size);
#else
      REQUIRE(device::to_device(gpu, input.data(), size, nullptr) == 0);
      REQUIRE(device::drain(nullptr) == 0);
#endif
      w.save(writes, 0);
      w.flush();
    }
#ifdef CKV_MOCK_GPU
    std::memset(gpu, 0, size);
#else
    REQUIRE(device::to_device(gpu, output.data(), size, nullptr) == 0);
    REQUIRE(device::drain(nullptr) == 0);
#endif
    if (replaced) REQUIRE(client.acquire({"block-a"}).empty());
    auto reads = plan(client.acquire(keys));
    REQUIRE(!reads[0].stage && bool(reads[1].stage) == !recover);
    auto before = w.read_bytes();
    w.restore(reads);
    w.flush();
    auto submitted = w.read_bytes() - before;
    REQUIRE(submitted == (recover ? size : size / 2));
#ifndef CKV_MOCK_GPU
    REQUIRE(device::to_host(output.data(), gpu, size, nullptr) == 0);
    REQUIRE(device::drain(nullptr) == 0);
#endif
    REQUIRE(input == output);
    std::printf("PASS phase=%s SSD bytes=%lu verified=%zu\n", argv[3],
                submitted, size);
  }
#ifndef CKV_MOCK_GPU
  REQUIRE(device::release(gpu) == 0);
#endif
} catch (const std::exception& e) {
  std::fprintf(stderr, "worker integration: %s\n", e.what());
  return 1;
}
