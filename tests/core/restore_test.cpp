// SPDX-License-Identifier: Apache-2.0
// Exercise the real queue, DMA planner and slot lifecycle on host memory.
// Emulate CUDA submission and out-of-order NVMe completions.
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

#include "cuda/mla.h"
#include "transfer.h"

#define CHECK(expr)                                \
  do {                                             \
    if (!(expr)) {                                 \
      std::fprintf(stderr, "Failed: %s\n", #expr); \
      return 1;                                    \
    }                                              \
  } while (false)

#include "executor.h"
#include "uring_mock.h"

constexpr uint64_t block = 8ull << 20;
constexpr int tokens = 256;
constexpr int page = 16;
struct ckv_io {
  unsigned char* staging;
  std::vector<ckv_result> pending;
  uint64_t serial = 0;
  bool short_read = false, mla = false;
};

// Complete the shorter tail first. Withhold the head until the GPU queue
// has actually submitted the tail, so a whole-block wait fails this test.
constexpr uint64_t mla_bytes = 7776ull << 10;
static std::atomic<bool> tail_seen{false};
int ScatterMla(const uint64_t*, MlaBlock* jobs, int64_t count, int64_t, int64_t,
               int, void*, void*, int64_t, const MlaRange* ranges) {
  if (count == 4) return cudaSuccess;  // Disjoint chunks share one batch.
  if (!ranges || count != 1 || jobs->skip != 37) return cudaErrorInvalidValue;
  auto [offset, bytes] = ranges[0];
  if (offset == block / 2 && bytes == mla_bytes - offset)
    tail_seen = true;
  else if (offset || bytes != block / 2 || !tail_seen)
    return cudaErrorInvalidValue;
  jobs->copies = 1;
  return 0;
}

extern "C" int ckv_read(ckv_io_t* c, uintptr_t block_id, uint64_t ref,
                        uint64_t dst, uint64_t offset, uint64_t bytes,
                        uint64_t* rid) {
  if (ref != 11 || dst + bytes > 2 * block || offset + bytes > block ||
      dst % block != offset)
    return -EINVAL;
  *rid = ++c->serial;
  // Each half of a block carries a different value to expose range mixups.
  for (uint64_t i = 0; i < bytes;) {
    auto n = std::min(bytes - i, block / 2 - (offset + i) % (block / 2));
    std::memset(c->staging + dst + i, 2 * block_id + (offset + i) / (block / 2),
                n);
    i += n;
  }
  c->pending.push_back({*rid, 0, bytes - c->short_read});
  return 0;
}

extern "C" int ckv_poll(ckv_io_t* c, ckv_result* out, uint32_t limit,
                        WritePressure) {
  uint32_t n = 0;
  while (!c->pending.empty() && n < limit) {
    if (c->mla && c->pending.size() == 1 && !tail_seen) break;
    out[n++] = c->pending.back();
    c->pending.pop_back();
  }
  return n;
}

int main() {
  using namespace cascadekv;
  std::vector<unsigned char> host(2 * block), gpu(2 * block);
  ckv_io client{host.data(), {}};
  Region slots[] = {{uintptr_t(host.data()), 11, 0},
                    {uintptr_t(host.data() + block), 11, block}};
  uint64_t streams[] = {1, 2};
  auto* q = cascadekv_cross_queue_create_pipelined(
      gpu.data(), 16, 1024, 2 * tokens / page, 0, 4, streams, page, 0, 2);
  CHECK(q);
  std::array<int64_t, 2 * tokens> map{};
  std::iota(map.begin(), map.end(), 0);
  Input items[] = {{1, block, 0, tokens, 0}, {2, block, tokens, tokens, 0}};
  items[0].disk_pin = {1, 11, 0};
  items[1].disk_pin = {2, 12, 1};
  ckv_result other[CKV_IO_BURST]{};
  for (auto [parts, qd] :
       {std::pair{1, 1}, {2, 1}, {2, 2}, {2, 4}, {3, 4}, {3, 8}, {4, 8}}) {
    for (auto& item : items) item.chunk_bytes = parts == 3 ? 3ull << 20 : 0;
    auto* lane = cascadekv_lane_create(&client, slots, 2, qd);
    CHECK(lane);
    CHECK(
        !cascadekv_lane_restore(0, lane, q, items, 2, map.data(), map.size()));
    int expected_peak = std::min(qd, 2 * parts);
    for (bool short_read : {false, true}) {
      client.short_read = short_read;
      std::fill(gpu.begin(), gpu.end(), 0);
      items[0].skip = page;
      auto* req = cascadekv_lane_restore(parts, lane, q, items, 2, map.data(),
                                         map.size());
      CHECK(req && cascadekv_lane_slot(lane, -1) == -1);
      std::vector<ckv::Ticket> done;
      while (cascadekv_lane_busy(lane)) {
        CHECK(cascadekv_lane_drive(lane, other, 1) == 0);
        const auto& pins = completed_reads(lane);
        done.insert(done.end(), pins.begin(), pins.end());
      }
      CHECK(done.size() == (short_read ? 0 : 2));
      if (!short_read) CHECK(done[0].lease != done[1].lease);
      CHECK(cascadekv_lane_peak_reads(lane) == expected_peak);
      const int expected = short_read ? -EIO : 0;
      CHECK(cascadekv_lane_finish(lane, req, nullptr) == expected);
      if (short_read) {
        CHECK(
            std::all_of(gpu.begin(), gpu.end(), [](auto b) { return b == 0; }));
        continue;
      }
      for (size_t i = 0; i < gpu.size(); ++i) {
        int value = i < block * page / tokens ? 0 : 2 + i / (block / 2);
        CHECK(gpu[i] == value);
      }
    }
    cascadekv_lane_destroy(lane);
  }
  cascadekv_queue_destroy(q);

  client.short_read = false;
  // Hold the first stream at the fence so the other must take a chunk too.
  static std::atomic<unsigned> waited{0};
  fake_cuda::on_wait = [](cudaStream_t stream, cudaEvent_t event) {
    const unsigned bit = uintptr_t(stream);
    if (event != reinterpret_cast<cudaEvent_t>(&waited) ||
        (waited.fetch_or(bit) & bit))
      std::abort();
    auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (waited != 3 && std::chrono::steady_clock::now() < limit)
      std::this_thread::yield();
  };
  q = cascadekv_cross_queue_create_pipelined(
      gpu.data(), 16, 1024, 2 * tokens / page, 0, 1, streams, page, 0, 2);
  {
    auto* lane = cascadekv_lane_create(&client, slots, 2, 4);
    auto* req =
        enqueue_restore(2, lane, q, items, 2, map.data(), map.size(), &waited);
    CHECK(req);
    while (cascadekv_lane_busy(lane))
      CHECK(cascadekv_lane_drive(lane, other, 0) == 0);
    CHECK(!cascadekv_lane_finish(lane, req, nullptr) && waited == 3);
    cascadekv_lane_destroy(lane);
  }
  cascadekv_queue_destroy(q);
  fake_cuda::on_wait = nullptr;
  client.mla = true;
  uint64_t layers[27],
      scratch[] = {uintptr_t(gpu.data()), uintptr_t(gpu.data() + block)};
  std::fill_n(layers, 27, uintptr_t(gpu.data()));
  // Out-of-order chunks can share a slot map. Overlaps and independent
  // mappings that alias the same physical pages must still fall back.
  MlaBlock batch[4];
  std::fill_n(batch, 4, MlaBlock{host.data(), map.data(), tokens, 37, 0});
  MlaRange ranges[] = {{3072, 1024}, {0, 1024}, {2048, 1024}, {1024, 1024}};
  auto submit = [&] {
    return RestoreMla(layers, batch, 4, 27, 1152, tokens, 0, gpu.data(),
                      host.data(), block, ranges);
  };
  CHECK(submit() == cudaSuccess);
  ranges[3].bytes += 16;
  CHECK(submit() == -1);
  ranges[3].bytes -= 16;
  auto alias = map;
  batch[3].slots = alias.data();
  CHECK(submit() == -1);

  q = cascadekv_mla_queue_create_pipelined(layers, 27, 1152, tokens, 0, 4,
                                           streams, scratch, block, 2);
  auto* lane = cascadekv_lane_create(&client, slots, 1, 2);
  CHECK(q && lane);
  Input item{1, mla_bytes, 0, tokens, 37};
  item.chunk_bytes = block / 2;
  auto* req = cascadekv_lane_restore(2, lane, q, &item, 1, map.data(), tokens);
  CHECK(req);
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (cascadekv_lane_busy(lane)) {
    CHECK(std::chrono::steady_clock::now() < deadline);
    CHECK(cascadekv_lane_drive(lane, other, 0) == 0);
  }
  Row rows[2];
  CHECK(!cascadekv_lane_finish(lane, req, rows));
  CHECK(tail_seen && rows[1].gpu.start < rows[0].burst);
  cascadekv_queue_destroy(q);

  // The tail arrives first. Recycling a request must start a new mapping.
  device::Transfer transfer{};
  transfer.layers = 27;
  transfer.width = 1152;
  auto run = [](const device::Transfer&, device::Stream,
                const device::JobQueue& queue) {
    device::TransferJob job;
    while (queue.take(queue.owner, job, true)) {
      const bool tail = job.range.offset != 0;
      using namespace std::chrono;
      auto now = steady_clock::now().time_since_epoch();
      job.start = duration_cast<nanoseconds>(now).count();
      if (tail) tail_seen = true;
      queue.complete(
          job, job.start,
          job.first_chunk == tail && bool(job.ready) == tail ? 0 : -EINVAL);
    }
  };
  q = device::start_queue(transfer, 0, 1, 1, streams, nullptr, 1, run);
  CHECK(q);
  for (int i = 0; i < 2; ++i) {
    tail_seen = false;
    req = enqueue_restore(2, lane, q, &item, 1, map.data(), tokens, &item);
    CHECK(req);
    while (cascadekv_lane_busy(lane))
      CHECK(cascadekv_lane_drive(lane, other, 0) == 0);
    CHECK(!cascadekv_lane_finish(lane, req, nullptr));
  }
  cascadekv_lane_destroy(lane);
  cascadekv_queue_destroy(q);
  {
    cascadekv::device::Layout layout{};
    layout.mla = true;
    auto stream = reinterpret_cast<cudaStream_t>(&layout);
    CHECK(layout.probe_mla_dma(host.data(), stream) == cudaSuccess);
    CHECK(!layout.scratch && layout.restore_streams() == 1);

    // One submitter and one completion thread per simulated TP rank.
    Queue* queues[4]{};
    for (int rank = 0; rank < 4; ++rank) {
      Geometry g{};
      g.rank = g.device = rank;
      g.ranks = 4;
      g.layers = 27;
      g.width = 1152;
      g.page = page;
      g.blocks = tokens / page;
      g.pools.assign(layers, layers + g.layers);
      fake_cuda::selections[rank] = 0;
      fake_cuda::events[rank] = 0;
      uint64_t ids[] = {uint64_t(rank + 1), 0};
      queues[rank] = layout.open(g, ids, nullptr);
      CHECK(queues[rank]);
    }
    for (auto* queue : queues) cascadekv_queue_destroy(queue);
    for (int rank = 0; rank < 4; ++rank) {
      CHECK(fake_cuda::selections[rank] == 2);
      CHECK(fake_cuda::events[rank] == 8);
    }
    for (auto rc : {cudaErrorNotSupported, cudaErrorCallRequiresNewerDriver}) {
      fake_cuda::batch_error = rc;
      CHECK(layout.probe_mla_dma(host.data(), stream) == cudaSuccess);
      CHECK(layout.scratch && layout.restore_streams() == 2);
      CHECK(cudaGetLastError() == cudaSuccess);
    }
    fake_cuda::batch_error = cudaErrorInvalidValue;
    CHECK(layout.probe_mla_dma(host.data(), stream) == cudaErrorInvalidValue);
    CHECK(cudaGetLastError() == cudaErrorInvalidValue);
  }
  // A 1 MiB boundary splits both a page and a 1152-byte latent vector.
  // Feed chunks backwards and check the prefix after each complete block.
  constexpr uint64_t chunk = 1 << 20, width = 1152;
  for (int l = 0; l < 27; ++l)
    layers[l] = uintptr_t(gpu.data() + l * tokens * width);
  for (uint64_t i = 0; i < mla_bytes; ++i) host[i] = 1 + (i + i / 4096) % 251;
  for (bool fragmented : {false, true}) {
    for (int t = 0; t < tokens; ++t)
      map[t] = fragmented ? ((t / page * 7) % 16) * page + t % page : t;
    for (int skip : {0, 37}) {
      std::fill(gpu.begin(), gpu.end(), 0);
      MlaBlock b{host.data(), map.data(), tokens, skip, 0};
      uint64_t segments = 0;
      for (int j = 7; j >= 0; --j) {
        MlaRange r{j * chunk, std::min(chunk, mla_bytes - j * chunk)};
        CHECK(RestoreMla(layers, &b, 1, 27, width, tokens, 0, gpu.data(),
                         nullptr, 0, &r, true) == cudaSuccess);
        segments += b.copies;
      }
      if (!skip) CHECK(segments == (fragmented ? 439 : 34));
      for (int l = 0; l < 27; ++l)
        for (int t = 0; t < tokens; ++t) {
          auto* dst = gpu.data() + (l * tokens + map[t]) * width;
          auto* src = host.data() + (l * tokens + t) * width;
          if (t < skip)
            CHECK(std::all_of(dst, dst + width, [](auto x) { return !x; }));
          else
            CHECK(std::memcmp(dst, src, width) == 0);
        }
    }
  }
  return 0;
}
