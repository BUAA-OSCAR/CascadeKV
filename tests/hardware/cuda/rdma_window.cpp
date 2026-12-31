// SPDX-License-Identifier: Apache-2.0
#include "cuda/rdma.h"
#include <cuda_runtime_api.h>
#include <array>
#include <atomic>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <vector>
using namespace cascadekv;
using namespace cascadekv::device;
constexpr int page = 16, tokens = 256, width = 1152, layers = 27;
constexpr size_t chunk = 1 << 20, stride = width * tokens,
                 block = stride * layers;
constexpr size_t repeats = 64, n = repeats * 8;
struct ProbePlan {
  size_t taken = 0, released = 0;
  Stream model = nullptr;
  Event ready = nullptr;
  std::atomic<bool> tail_done{false}, model_done{false};
  std::array<TransferJob, n> items;
};
struct ProbeRecord {
  ProbePlan* p;
  unsigned index;
};
int main(int argc, char** argv) {
  if (argc < 2 || (std::strcmp(argv[1], "4") && std::strcmp(argv[1], "8") &&
                   std::strcmp(argv[1], "16"))) {
    std::fprintf(stderr, "usage: rdma_window_test {4|8|16} [disjoint]\n");
    return 1;
  }
  // A single block only has eight chunks. Two independent destinations
  // allow the 16-slot window to fill without weakening the hazard check.
  const size_t targets = argc > 2 ? 2 : 1;
  const size_t host_bytes = 2 * targets * block;
  const char* nic = std::getenv("CKV_TEST_H2D_NIC");
  if (!nic || !*nic) return 77;
  check(select(0), "device");
  unsigned char* host = nullptr;
  check(cudaMallocHost(reinterpret_cast<void**>(&host), host_bytes), "host");
  for (size_t i = 0; i < host_bytes; ++i)
    host[i] =
        uint8_t((i * 13 + i / 19 + i / stride + 37 * (i / block)) % 251 + 1);
  Geometry g{};
  g.layers = layers;
  g.mla = true;
  g.blocks = 16 * targets;
  g.page = page;
  g.width = width;
  g.ranks = 1;
  g.staging_bytes = host_bytes;
  Layout layout{};
  layout.nic = nic;
  layout.mla = true;
  layout.shards = 1;
  layout.rdma_qd = std::atoi(argv[1]);
  // Leave each layer's page-rounded DMA-BUF inside our own allocation.
  const size_t mask = sysconf(_SC_PAGESIZE) - 1;
  const size_t span = (targets * stride + mask) & ~mask;
  void* raw;
  check(cudaMalloc(&raw, layers * span + mask), "GPU");
  const auto base = (uintptr_t(raw) + mask) & ~mask;
  for (int i = 0; i < layers; ++i) g.pools.push_back(base + i * span);
  Transfer transfer{};
  transfer.rdma = open_rdma(g, layout, {{host, host_bytes}});
  if (!rdma_pipelined(*transfer.rdma)) return 1;
  Stream stream;
  check(create_stream(&stream), "stream");
  std::array<std::array<int64_t, tokens>, repeats> slots;
  std::array<ProbeRecord, n> cookies;
  ProbePlan p{};
  // Two alternating sources target the same pages through distinct maps.
  // Permuting chunks makes missing a completion visible in the final bytes.
  for (unsigned i = 0; i < repeats; i++) {
    for (int t = 0; t < tokens; t++)
      slots[i][t] =
          (i % targets) * tokens + ((t / page * 7 + 5) % 16) * 16 + t % 16;
    for (size_t c = 0; c < 8; c++) {
      size_t pos = ((c * 3 + 2) % 8) * chunk, index = i * 8 + c;
      cookies[index] = {&p, unsigned(index)};
      p.items[index] = {&cookies[index],
                        {host + (i % (2 * targets)) * block, slots[i].data(),
                         tokens, 0, 0, 0},
                        {pos, std::min(chunk, block - pos)}};
      p.items[index].first_chunk = c == 0;
    }
  }
  auto take = [](void* ptr, TransferJob& out, bool) {
    auto& p = *static_cast<ProbePlan*>(ptr);
    if (p.taken == n) return false;
    if (p.model && p.taken == kBatch) {
      // Submit B's producer fence while A's last chunks are still on SSD.
      // B cannot reuse its pages yet. A must retire independently.
      check(cudaLaunchHostFunc(
                p.model,
                [](void* arg) {
                  auto& plan = *static_cast<ProbePlan*>(arg);
                  for (int i = 0; i < 1000 && !plan.tail_done; ++i)
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                  if (!plan.tail_done) std::abort();
                  plan.model_done = true;
                },
                &p),
            "gate next group");
      check(record(p.ready, p.model), "producer fence");
      p.items[8].ready = p.ready;
    }
    out = p.items[p.taken++];
    return true;
  };
  auto release = [](const TransferJob& j, int64_t done, int rc) {
    const auto& m = *static_cast<ProbeRecord*>(j.token);
    if (rc || !j.start || j.start > done || m.p->released != m.index)
      std::abort();
    ++m.p->released;
    if (m.index == 7) m.p->tail_done = true;
    if (m.index == 8 && m.p->model && !m.p->model_done) std::abort();
  };
  if (targets == 2) {
    check(create_stream(&p.model), "model");
    check(create_event(&p.ready), "producer fence");
    // A long dependency before posting must not expire the NIC timeout.
    check(cudaLaunchHostFunc(
              stream,
              [](void*) {
                std::this_thread::sleep_for(std::chrono::milliseconds(3100));
              },
              nullptr),
          "delay destination");
  }
  rdma_run(transfer, stream, {&p, take, release});
  if (p.taken != n || p.released != n) std::abort();
  std::vector<uint8_t> out(targets * stride);
  for (int l = 0; l < layers; l++) {
    check(cudaMemcpy(out.data(), (void*)g.pools[l], out.size(),
                     cudaMemcpyDeviceToHost),
          "readback");
    for (size_t i = repeats - targets; i < repeats; ++i) {
      auto* src = host + (i % (2 * targets)) * block + stride * l;
      for (int t = 0; t < tokens; t++)
        if (std::memcmp(out.data() + slots[i][t] * width, src + t * width,
                        width))
          std::abort();
    }
  }
  printf(
      "PASS %zu shuffled chunks, %zu destination blocks, ordered retirement "
      "and exact bytes\n",
      n, targets);
  transfer.rdma.reset();
  if (p.ready) check(destroy_event(p.ready), "producer fence");
  if (p.model) check(destroy_stream(p.model), "model");
  check(destroy_stream(stream), "stream");
  check(cudaFree(raw), "free");
  check(cudaFreeHost(host), "free host");
}
