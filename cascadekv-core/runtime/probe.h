// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace ckv {
struct DeviceProbe {
  static constexpr size_t bytes = 4u << 20;
  void* host = nullptr;
  void* gpu = nullptr;
  cascadekv::device::Stream stream = nullptr;

  DeviceProbe() = default;
  DeviceProbe(const DeviceProbe&) = delete;
  DeviceProbe& operator=(const DeviceProbe&) = delete;
  static void check(int rc) {
    if (rc) throw std::runtime_error(cascadekv::device::error_string(rc));
  }

  // The file probe reuses the same pinned allocation for its direct reads.
  void init(int ordinal, size_t staging = bytes, size_t reference = bytes) {
    check(cascadekv::device::select(ordinal));
    check(cascadekv::device::allocate_host(
        &host, std::max({staging, bytes, reference})));
    std::memset(host, 0x69, std::max(bytes, reference));
    check(cascadekv::device::allocate(&gpu, std::max(bytes, reference)));
    check(cascadekv::device::create_stream(&stream));
  }
  ~DeviceProbe() {
    if (stream) cascadekv::device::destroy_stream(stream);
    if (gpu) cascadekv::device::release(gpu);
    if (host) cascadekv::device::release_host(host);
  }

  // Return sustained H2D GiB/s and CPU submission time in microseconds.
  std::pair<double, double> measure(size_t reference = bytes) {
    using Clock = std::chrono::steady_clock;
    constexpr int rounds = 7, copies = 16;
    auto batch = [&](size_t size) {
      auto start = Clock::now();
      for (int i = 0; i < copies; ++i)
        check(cascadekv::device::to_device(gpu, host, size, stream));
      auto submitted = Clock::now();
      check(cascadekv::device::drain(stream));
      return std::pair{
          std::chrono::duration<double>(Clock::now() - start).count(),
          std::chrono::duration<double>(submitted - start).count()};
    };
    check(cascadekv::device::to_device(gpu, host, bytes, stream));
    check(cascadekv::device::drain(stream));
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
