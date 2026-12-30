// SPDX-License-Identifier: Apache-2.0
// Device-only restore path including CascadeKV descriptor planning.
// Eight DeepSeek blocks in flight. No filesystem or inference in timed region.
#include "hip/backend.h"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace cascadekv;
using Clock = std::chrono::steady_clock;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)
#define HIP(x) CHECK((x) == hipSuccess)

namespace {
constexpr int blocks = 8, layers = 27, width = 1152, page = 16;
constexpr size_t layer = kBlock * width, block = layer * layers;
constexpr size_t bytes = block * blocks;
constexpr int cycles = 4;
struct Bench {
  unsigned char *host = nullptr, *pool = nullptr;
  void* scratch[2]{};
  hipStream_t stream[2]{};
  int64_t slots[blocks][kBlock];
  device::Transfer op{};

  Bench() {
    host = static_cast<unsigned char*>(std::aligned_alloc(4096, bytes));
    CHECK(host);
    for (size_t i = 0; i < bytes; ++i)
      host[i] = (i * 13 ^ (i >> 11) ^ (i >> 22)) % 251;
    HIP(hipHostRegister(host, bytes, hipHostRegisterDefault));
    HIP(hipMalloc(&pool, bytes));
    op.layers = layers;
    op.width = width;
    op.capacity = kBlock * blocks;
    op.scratch_bytes = block;
    for (int l = 0; l < layers; ++l)
      op.ptrs[l] = uintptr_t(pool + l * layer * blocks);
    for (int i = 0; i < 2; ++i) {
      int priority = 0;
      CHECK(!device::create_high_priority_stream(&stream[i], &priority));
      HIP(hipMalloc(&scratch[i], block));
    }
  }
  ~Bench() {
    for (int i = 0; i < 2; ++i) {
      (void)hipStreamDestroy(stream[i]);
      (void)hipFree(scratch[i]);
    }
    (void)hipFree(pool);
    (void)hipHostUnregister(host);
    std::free(host);
  }
  void measure(int mode, bool fragmented, size_t chunk, int round) {
    const int streams = mode == 2 ? 2 : 1;
    op.mla_batch_dma = mode == 0;
    for (int b = 0; b < blocks; ++b)
      for (int t = 0; t < kBlock; ++t) {
        int p = fragmented ? kBlock / page - 1 - t / page : t / page;
        slots[b][t] = b * kBlock + p * page + t % page;
      }
    if (round < 0) {
      HIP(hipMemset(pool, 0xff, bytes));
      HIP(hipDeviceSynchronize());
    }
    size_t copies = 0;
    double elapsed = 0, submitted = 0;
    for (int cycle = 0; cycle < cycles; ++cycle) {
      auto begin = Clock::now();
      // Keep the same eight logical blocks per drain in all modes.
      for (int b = 0; b < blocks; ++b) {
        TransferBlock item{host + b * block, slots[b], kBlock, 0, 0};
        for (size_t off = 0; off < block; off += chunk) {
          TransferRange r{off, std::min(chunk, block - off)};
          int s = (b + off / chunk) % streams;
          CHECK(!op.submit(&item, &r, 1, stream[s], mode ? scratch[s] : nullptr));
          copies += item.copies;
        }
      }
      const auto issued = Clock::now();
      for (int i = 0; i < streams; ++i) HIP(hipStreamSynchronize(stream[i]));
      elapsed += std::chrono::duration<double>(Clock::now() - begin).count();
      submitted += std::chrono::duration<double>(issued - begin).count();
    }
    if (round < 0) {
      std::vector<unsigned char> out(bytes);
      HIP(hipMemcpy(out.data(), pool, bytes, hipMemcpyDeviceToHost));
      for (int b = 0; b < blocks; ++b)
        for (int l = 0; l < layers; ++l)
          for (int t = 0; t < kBlock; t += page)
            CHECK(!std::memcmp(out.data() + l * layer * blocks + slots[b][t] * width,
                               host + b * block + l * layer + t * width, page * width));
      return;
    }
    const char* names[] = {"batch", "single", "dual"};
    std::printf("%s,%s,%zu,%d,%zu,%.6f,%.3f,%.3f\n", names[mode],
                fragmented ? "fragmented" : "contiguous", chunk,
                round, copies / (cycles * blocks), bytes * cycles / elapsed / (1ull << 30),
                elapsed * 1e6 / (cycles * blocks), submitted * 1e6 / (cycles * blocks));
    std::fflush(stdout);
  }
};
}  // namespace

int main() {
  HIP(hipSetDevice(0));
  Bench bench;
  std::puts("mode,layout,chunk,round,h2d_per_block,GiB_s,us_per_block,submit_us_per_block");
  // Rotate order and reverse every third round to cover all six permutations.
  const int order[][3] = {{0,1,2},{1,2,0},{2,0,1},{2,1,0},{0,2,1},{1,0,2}};
  for (size_t chunk : {block, size_t(1 << 20)})
    for (bool fragmented : {false, true})
      for (int round = -1; round < 12; ++round)
        for (int mode : order[round < 0 ? 0 : round % 6])
          bench.measure(mode, fragmented, chunk, round);
}
