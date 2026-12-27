// SPDX-License-Identifier: Apache-2.0
// Exercise real CUDA kernels, metadata, shared staging, O_DIRECT and io_uring.
// One GPU suffices: run the rank workers in sequence under one scheduler.
#include "worker.h"
#include "ckv/profile.h"
#include <cuda_runtime_api.h>
#include <cstdio>
#include <stdexcept>
#include <unistd.h>

using namespace cascadekv;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)

int main(int argc, char** argv) try {
  CHECK(argc == 5);
  const auto cfg = ckv::Profile::load(argv[1]);
  std::string phase = argv[3], key = argv[4];
  bool read = phase == "read" || phase == "skip";
  bool mla = cfg.single_mla();
  int tp = cfg.ranks, layers = mla ? 27 : 48;
  int width = mla ? 1152 : 2048 / tp;
  size_t bytes = cfg.block_bytes;
  auto engine = "cross-tp-" + std::to_string(getpid());
  ckv::Metadata index(argv[2], argv[1], engine, "portable-test", -1, tp, 4);
  auto found = index.acquire({key});
  if (phase == "miss") {
    CHECK(found.empty());
    return 0;
  }
  CHECK(found.size() == size_t(read));
  auto ticket = read ? found.at(0) : index.reserve({key}).at(0);
  CHECK(ticket.generation && (!read || !ticket.stage));
  Op op{ticket.generation, ticket.slot, phase == "skip" ? 37u : 0u,
        {}, ticket.lease, ticket.flight, ticket.stage};
  for (int i = 0; i < 16; ++i) op.pages[i] = (i * 7 + (read ? 5 : 1)) % 16;
  // Independent byte oracle for NHD and layer-major MLA, with permuted
  // physical pages. Every plane, token and global head has its own pattern.
  for (int step = 0; step < tp; ++step) {
    int rank = phase == "mismatch" ? tp - 1 - step : step;
    std::vector<unsigned char> host(bytes, 0), result(bytes);
    for (int t = op.skip; t < 256; ++t) {
      int page = op.pages[t / 16];
      for (int p = 0; p < (mla ? layers : layers * 2); ++p) {
        size_t row = mla ? p * 256 + page * 16 + t % 16 :
                           (page * 96 + p) * 16 + t % 16;
        for (int x = 0; x < width; ++x) {
          int global = x + (mla ? 0 : rank * width);
          host[row * width + x] =
              (p * 139 + t * 73 + global * 11 + (global >> 8) * 37 + key[0]) & 255;
        }
      }
    }
    if (phase == "mismatch" && rank == 1) host[bytes - 1] ^= 1;
    void* gpu = nullptr;
    CHECK(cudaMalloc(&gpu, bytes) == cudaSuccess);
    std::vector<uint64_t> pools;
    for (int l = 0; l < (mla ? layers : 1); ++l)
      pools.push_back(uintptr_t(gpu) + l * width * 256);
    {
      Worker w({rank, tp, 0, 16, layers, width, 16, 4, bytes, Stage::Full,
                argv[1], engine, pools, false, argv[2], "portable-test", 0, mla});
      if (read) {
        CHECK(cudaMemset(gpu, 0, bytes) == cudaSuccess);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        w.restore({op});
        w.flush();
        CHECK(w.read_bytes() == bytes);
        CHECK(cudaMemcpy(result.data(), gpu, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(host == result);
      } else {
        CHECK(cudaMemcpy(gpu, host.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        w.save({op}, 0);
        w.flush();
        if (!step && tp == 2) CHECK(index.acquire({key}).empty());
      }
    }
    CHECK(cudaFree(gpu) == cudaSuccess);
    if (phase == "partial") break;
  }
  if (phase == "mismatch") CHECK(index.acquire({key}).empty());
  std::printf("PASS %s tp=%d key=%s rank_bytes=%zu chunk=%lu\n", argv[3], tp,
              argv[4], bytes, cfg.chunk_bytes());
} catch (const std::exception& e) {
  std::fprintf(stderr, "portable test: %s\n", e.what());
  return 1;
}
