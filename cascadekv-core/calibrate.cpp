// SPDX-License-Identifier: Apache-2.0
#include "ckv/io.h"
#include "ckv/profile.h"

#include <cuda_runtime_api.h>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace ckv {
namespace {
using Clock = std::chrono::steady_clock;
constexpr uint64_t MiB = 1 << 20;
constexpr uint64_t GiB = 1 << 30;
double seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

void check(cudaError_t rc) {
  if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

// Only ckv-meta calls this, before publishing the socket. Release its CUDA
// context before the inference workers size their GPU allocations.
void measure_h2d(Profile& p) {
  constexpr size_t bytes = 4 * MiB;
  void *host, *gpu;
  check(cudaSetDevice(0));
  check(cudaMallocHost(&host, bytes));
  std::memset(host, 0x69, bytes);
  check(cudaMalloc(&gpu, bytes));
  cudaStream_t stream;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  auto copy = [&] {
    check(cudaMemcpyAsync(gpu, host, bytes, cudaMemcpyHostToDevice, stream));
  };
  copy();
  check(cudaStreamSynchronize(stream));
  constexpr int rounds = 7, copies = 16;
  double transfer = 0, submission = 0;
  for (int r = 0; r < rounds; ++r) {
    auto start = Clock::now();
    for (int i = 0; i < copies; ++i) copy();
    submission += seconds(start);
    check(cudaStreamSynchronize(stream));
    transfer += seconds(start);
  }
  p.h2d_gib_s = double(bytes * rounds * copies) / GiB / transfer;
  p.control_us = submission * 1e6 / (rounds * copies);
  check(cudaStreamDestroy(stream));
  check(cudaFree(gpu));
  check(cudaFreeHost(host));
  check(cudaDeviceReset());
}
}  // namespace

void calibrate(Profile& p, ckv_io_t* io) {
  if (!p.recreate_blobstore)
    throw std::runtime_error("calibration needs a fresh pool");
  measure_h2d(p);
  // Use the same striped queues and thick KVCache blobs as normal reads.
  // No metadata blob or user-selected LBA range is used for scratch data.
  const uint64_t width = p.devices.size() * stripe;
  const uint64_t limit = p.calibration_limit();
  if (limit < width)
    throw std::runtime_error(
        "calibration needs a full stripe per outstanding read");
  void* host;
  uint64_t region;
  if (ckv_alloc(io, limit * p.read_qd, &host, &region))
    throw std::runtime_error("cannot allocate calibration staging");
  std::memset(host, 0xa7, limit * p.read_qd);
  const auto blocks = std::min(
      p.extent_count(), std::max<uint64_t>(1, 256 * MiB / p.block_bytes));
  // Write and drain only the new pool's first data blobs, including the
  // partial last range. Never benchmark an unwritten or trimmed namespace.
  for (uint64_t b = 1; b <= blocks; ++b) {
    for (uint64_t pos = 0; pos < p.block_bytes; pos += limit) {
      uint64_t id;
      if (ckv_write(io, b, region, 0, pos, std::min(limit, p.block_bytes - pos),
                    &id))
        throw std::runtime_error("calibration write failed");
      ckv_result result;
      int n;
      do {
        n = ckv_poll(io, &result, 1);
      } while (!n);
      if (n < 0 || result.status)
        throw std::runtime_error("calibration write completion failed");
    }
  }
  auto scan = [&](uint64_t size, double* control) {
    auto per_block = p.block_bytes / size;
    auto count = std::max<uint64_t>(p.read_qd, 256 * MiB / size);
    uint64_t sent = 0, done = 0;
    double cpu = 0;
    std::vector<unsigned> free;
    std::vector<unsigned> slots(count);
    for (unsigned i = 0; i < p.read_qd; ++i) free.push_back(i);
    uint64_t first = 0;
    auto start = Clock::now();
    while (done < count) {
      while (sent < count && !free.empty()) {
        auto slot = free.back();
        free.pop_back();
        uint64_t id;
        auto t = control ? Clock::now() : Clock::time_point{};
        int rc = ckv_read(io, 1 + sent / per_block % blocks, region,
                          slot * size, sent % per_block * size, size, &id);
        if (control) cpu += seconds(t);
        if (rc) throw std::runtime_error("calibration read failed");
        if (!sent) first = id;
        slots.at(id - first) = slot;
        ++sent;
      }
      ckv_result results[CKV_IO_BURST];
      auto t = control ? Clock::now() : Clock::time_point{};
      int n = ckv_poll(io, results, CKV_IO_BURST);
      if (n < 0) throw std::runtime_error("calibration poll failed");
      if (n && control) cpu += seconds(t);
      for (int j = 0; j < n; ++j) {
        if (results[j].status || results[j].completed_bytes != size)
          throw std::runtime_error("calibration read completion failed");
        free.push_back(slots.at(results[j].request_id - first));
      }
      done += n;
    }
    if (control) *control += cpu * 1e6 / count;
    return double(count * size) / GiB / seconds(start);
  };

  const int rounds = 5;
  std::vector<double> points;
  for (auto bytes = width; bytes <= limit; bytes *= 2) points.push_back(0);
  scan(width, nullptr);
  for (int r = 0; r < rounds; ++r) {
    for (size_t i = 0; i < points.size(); ++i) {
      auto j = r % 2 ? points.size() - 1 - i : i;
      points[j] += scan(width << j, nullptr) / rounds;
    }
  }
  for (size_t i = 0; i < points.size(); ++i)
    std::fprintf(stderr,
                 "CascadeKV scan bytes=%" PRIu64 " qd=%u mean=%.3f GiB/s\n",
                 width << i, p.read_qd, points[i]);
  auto window = sequential_window(points, 0.95);
  p.ssd_gib_s = window.peak;
  p.seq_kib = (stripe / 1024) << window.first;
  p.seq_max_kib = (stripe / 1024) << window.last;
  double control = 0;
  for (int i = 0; i < rounds; ++i)
    scan(std::min(limit, std::max(width, MiB)), &control);
  p.control_us += control / rounds;
  if (ckv_free(io, region))
    throw std::runtime_error("cannot free calibration staging");
  p.save_calibration();
}
}  // namespace ckv
