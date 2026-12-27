// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace ckv {
struct CudaProbe {
  static constexpr size_t bytes = 4u << 20;
  void* host = nullptr;
  void* gpu = nullptr;
  cudaStream_t stream = nullptr;

  static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
  }

  // The file probe reuses the same pinned allocation for its direct reads.
  void init(int ordinal, size_t staging = bytes, size_t reference = bytes) {
    check(cudaSetDevice(ordinal));
    check(cudaMallocHost(&host, std::max({staging, bytes, reference})));
    std::memset(host, 0x69, std::max(bytes, reference));
    check(cudaMalloc(&gpu, std::max(bytes, reference)));
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  }
  ~CudaProbe() {
    if (stream) cudaStreamDestroy(stream);
    if (gpu) cudaFree(gpu);
    if (host) cudaFreeHost(host);
  }

  // Return sustained H2D GiB/s and CPU submission time in microseconds.
  std::pair<double, double> measure(size_t reference = bytes) {
    using Clock = std::chrono::steady_clock;
    constexpr int rounds = 7, copies = 16;
    auto batch = [&](size_t size) {
      auto start = Clock::now();
      for (int i = 0; i < copies; ++i)
        check(cudaMemcpyAsync(gpu, host, size, cudaMemcpyHostToDevice, stream));
      auto submitted = Clock::now();
      check(cudaStreamSynchronize(stream));
      return std::pair{
          std::chrono::duration<double>(Clock::now() - start).count(),
          std::chrono::duration<double>(submitted - start).count()};
    };
    check(cudaMemcpyAsync(gpu, host, bytes, cudaMemcpyHostToDevice, stream));
    check(cudaStreamSynchronize(stream));
    double transfer = 0, submission = 0;
    for (int r = 0; r < rounds; ++r) {
      auto result = batch(bytes);
      transfer += result.first;
      submission +=
          reference == bytes ? result.second : batch(reference).second;
    }
    return {double(bytes * rounds * copies) / (1ull << 30) / transfer,
            submission * 1e6 / (rounds * copies)};
  }
};
}  // namespace ckv
