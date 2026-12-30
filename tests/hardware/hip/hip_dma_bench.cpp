// SPDX-License-Identifier: Apache-2.0
// Single-stream registered-host microbenchmark. No external KV storage.
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(expr) do { auto rc = (expr); if (rc != hipSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #expr, hipGetErrorString(rc)); \
  std::exit(1); } } while (0)
using Clock = std::chrono::steady_clock;
constexpr int depth = 8;
struct Plan {
  std::vector<void*> src, dst;
  std::vector<size_t> sizes;
  void issue(hipStream_t stream) {
    size_t failed = SIZE_MAX;
    CHECK(hipMemcpyBatchAsync(dst.data(), src.data(), sizes.data(), sizes.size(),
                              nullptr, nullptr, 0, &failed, stream));
  }
};

void run(const char* name, int layers, size_t bytes, int pages, hipStream_t stream) {
  const size_t size = layers * bytes * depth;
  auto* host = static_cast<unsigned char*>(std::aligned_alloc(4096, size));
  if (!host) std::abort();
  for (size_t i = 0; i < size; ++i) host[i] = (i * 13 ^ (i >> 11) ^ (i >> 22)) % 251;
  CHECK(hipHostRegister(host, size, hipHostRegisterDefault));
  unsigned char* gpu = nullptr;
  CHECK(hipMalloc(&gpu, size));
  Plan plan[depth];
  const size_t part = bytes / pages;
  for (int d = 0; d < depth; ++d) {
    for (int l = 0; l < layers; ++l) {
      const auto base = (d * layers + l) * bytes;
      for (int p = 0; p < pages; ++p) {
        plan[d].src.push_back(host + base + p * part);
        plan[d].dst.push_back(gpu + base + (pages - 1 - p) * part);
        plan[d].sizes.push_back(part);
      }
    }
  }
  std::vector<unsigned char> out(bytes);
  {
    CHECK(hipMemsetAsync(gpu, 0xff, size, stream));
    for (auto& p : plan) p.issue(stream);
    CHECK(hipStreamSynchronize(stream));
    for (int d = 0; d < depth; ++d)
      for (int l = 0; l < layers; ++l) {
        const auto base = (d * layers + l) * bytes;
        CHECK(hipMemcpy(out.data(), gpu + base, bytes, hipMemcpyDeviceToHost));
        for (int p = 0; p < pages; ++p)
          if (std::memcmp(out.data() + (pages - 1 - p) * part,
                          host + base + p * part, part)) std::abort();
      }
  }
  const int cycles = (size < (128u << 20)) ? 5 : 1;
  for (int r = 0; r < 12; ++r) {
    double elapsed = 0, submission = 0;
    for (int c = 0; c < cycles; ++c) {
      const auto start = Clock::now();
      for (auto& p : plan) p.issue(stream);
      const auto issued = Clock::now();
      CHECK(hipStreamSynchronize(stream));
      elapsed += std::chrono::duration<double>(Clock::now() - start).count();
      submission += std::chrono::duration<double>(issued - start).count();
    }
    std::printf("%s,%zu,%zu,%s,%d,%.5f,%.3f\n", name, plan[0].sizes.size(),
                part, "batch", r,
                size * cycles / elapsed / (1ull << 30),
                submission * 1e6 / (depth * cycles));
  }
  CHECK(hipFree(gpu));
  CHECK(hipHostUnregister(host));
  std::free(host);
}

int main() {
  hipStream_t stream;
  CHECK(hipSetDevice(0));
  CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  std::puts("layout,copies,bytes_per_copy,api,round,GiB_s,submit_us_per_block");
  run("mla_contiguous", 27, 256 * 1152, 1, stream);
  run("mla_fragmented", 27, 256 * 1152, 16, stream);
  run("gqa_contiguous", 1, 48ull << 20, 1, stream);
  run("gqa_fragmented", 1, 48ull << 20, 16, stream);
  CHECK(hipStreamDestroy(stream));
}
