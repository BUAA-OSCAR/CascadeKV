// SPDX-License-Identifier: Apache-2.0
#include "backend.h"
#include "cuda/cross_layer.h"
#include "cuda/mla.h"
#ifdef CKV_URING
#include "cuda/head_layout.h"
#include "cuda/page_layout.h"
#endif
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace cascadekv {
namespace device {
void Layout::init(const Geometry& g) {
  mla = g.pools.size() > 1;
  if (g.pools.empty() || (mla && int(g.pools.size()) != g.layers))
    throw std::invalid_argument("bad KV pools");

  bytes = uint64_t(g.layers) * g.width * kBlock * (mla ? 1 : 2);
  scratch = mla;
}

#ifdef CKV_URING
// Decide once before opening the queue. Never replay an in-flight restore.
int Layout::probe_mla_dma(const void* pinned, Stream stream) {
  scratch = true;
#if CUDART_VERSION >= 13000
  if (!pinned || !stream) return cudaErrorInvalidValue;
  void* tmp = nullptr;
  auto rc = cudaMalloc(&tmp, 32);
  if (rc != cudaSuccess) return rc;
  // Exercise two disjoint H2D copies without touching any live KV pages.
  void* dst[] = {static_cast<char*>(tmp) + 16, tmp};
  const void* src[] = {pinned, static_cast<const char*>(pinned) + 16};
  size_t sizes[] = {16, 16}, index = 0;
  cudaMemcpyAttributes attr{};
  attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  rc = cudaMemcpyBatchAsync(dst, src, sizes, 2, &attr, &index, 1, stream);
  const bool unsupported = rc == cudaErrorNotSupported ||
                           rc == cudaErrorCallRequiresNewerDriver;
  if (unsupported) {
    // Clear this expected runtime error before the first scatter launch.
    auto last = cudaGetLastError();
    rc = last == rc ? cudaSuccess : last;
  } else if (rc == cudaSuccess) {
    rc = cudaStreamSynchronize(stream);
  }
  auto released = cudaFree(tmp);
  if (rc != cudaSuccess) return rc;
  if (released != cudaSuccess) return released;
  scratch = unsupported;
#endif
  return cudaSuccess;
}
#endif

Queue* Layout::open(const Geometry& g, const uint64_t* stream_ids,
                    const uint64_t* scratch_ids) const {
  // During async prefill, let vLLM's small block-table copies run between
  // KV batches. Each cross-layer stream waits for its own batch to finish.
  const int cross_depth =
      g.async && (g.stage == Stage::Scheduler || g.stage == Stage::Full) ? 1
                                                                         : 4;
#ifdef CKV_URING
  if (mla && !scratch) {
    if (g.layers > 64 || g.width > 65536) return nullptr;
    Transfer op{};
    std::copy(g.pools.begin(), g.pools.end(), op.ptrs);
    op.layers = g.layers;
    op.width = g.width;
    op.capacity = int64_t(g.blocks) * g.page;
    op.device = g.device;
    op.mla_batch_dma = true;
    const char* trace = std::getenv("CASCADEKV_DEVICE_TRACE");
    op.trace = trace && std::strcmp(trace, "1") == 0;
    return start_queue(op, g.device, 4, 4, stream_ids, nullptr);
  }
  if (global_heads || pages) {
    Transfer op{};
    op.global_heads = global_heads;
    op.page_tp = pages ? g.ranks : 0;
    op.rank = g.rank;
    op.batched = pages;
    op.pool = reinterpret_cast<void*>(g.pools[0]);
    op.page_tokens = g.page;
    op.layers = g.layers;
    op.width = g.width;
    op.capacity = g.blocks;
    op.device = g.device;
    op.scratch_bytes = bytes;
    return start_queue(op, g.device, kBatch, cross_depth, stream_ids, scratch_ids);
  }
#endif
  return mla ? cascadekv_mla_queue_create_pipelined(
                   g.pools.data(), g.layers, g.width,
                   int64_t(g.blocks) * g.page, g.device, 4, stream_ids,
                   scratch_ids, bytes, 4)
             : cascadekv_cross_queue_create_pipelined(
                   reinterpret_cast<void*>(g.pools[0]), g.layers, g.width,
                   g.blocks, g.device, 4, stream_ids, g.page, 1, cross_depth);
}

int Layout::save(const Geometry& g, const Op& op, const int64_t* map,
                 void* output, bool snapshot, Stream stream) const {
#ifdef CKV_URING
  if (global_heads) {
    if (!snapshot) return cudaErrorInvalidValue;
    return gather_heads(g.pools[0], map, g.page, g.width, output, stream);
  }
#endif
  if (snapshot)
    return GatherSnapshot(g.pools.data(), mla, g.layers, g.width, g.page,
                          op.pages.data(), output, stream);
  auto* dst = static_cast<char*>(output);
  if (!mla) {
    uint64_t copies = 0;
    return cascadekv_cross_layer_dma_batch(
        reinterpret_cast<void*>(g.pools[0]), dst, map, g.layers, kBlock,
        g.width, g.blocks, g.page, 0, 0, g.device, stream, &copies);
  }
  for (int t = 0; t < kBlock;) {
    int end = t + 1;
    while (end < kBlock && map[end] == map[end - 1] + 1) ++end;
    for (int layer = 0; layer < g.layers; ++layer) {
      auto from =
          reinterpret_cast<const char*>(g.pools[layer]) + map[t] * g.width;
      int rc = to_host(dst + (layer * kBlock + t) * g.width, from,
                       (end - t) * g.width, stream);
      if (rc) return rc;
    }
    t = end;
  }
  return 0;
}

int Transfer::submit(TransferBlock* b, const TransferRange* ranges, int count,
                     Stream stream, void* scratch, Event* marks) const {
#ifdef CKV_URING
  if (global_heads)
    return restore_heads(pool, b, ranges, count, page_tokens, width, capacity,
                         device, stream, scratch);
#endif
  if (pool) {
    // The pool already spans all layers. Reuse the page-major planner
    // and place one event after all the copies in this batch.
    auto copy =
        batched ? cascadekv_cross_layer_dma_batch : cascadekv_cross_layer_dma;
    for (int i = 0; i < count; ++i) {
#ifdef CKV_URING
      if (page_tp && b[i].writer_tp && int(b[i].writer_tp) != page_tp) {
        int rc = restore_pages(pool, b[i], ranges[i], page_tokens, page_tp,
                               rank, capacity, device, stream);
        if (rc) return rc;
        continue;
      }
#endif
      if (ranges[i].bytes < 2ull * layers * width * b[i].tokens) {
        int rc = cascadekv_cross_layer_dma_range(
            pool, const_cast<void*>(b[i].host), b[i].slots, layers, b[i].tokens,
            width, capacity, page_tokens, b[i].skip, 1, device, stream,
            &b[i].copies, ranges[i].offset, ranges[i].bytes, batched);
        if (rc) return rc;
        continue;
      }
      int status = copy(pool, const_cast<void*>(b[i].host), b[i].slots, layers,
                        b[i].tokens, width, capacity, page_tokens, b[i].skip, 1,
                        device, stream, &b[i].copies);
      if (status) return status;
    }
    return 0;
  }

  auto launch = [&](int i, int n) {
    return RestoreMlaTimed(ptrs, b + i, n, layers, width, capacity, device,
                           stream, scratch, scratch_bytes,
                           marks ? marks + i * 3 : nullptr, ranges + i,
                           mla_batch_dma);
  };
  int rc = launch(0, count);
  if (rc == -1) {
    // The batch contains aliases. Preserve FIFO order on this stream.
    for (int i = 0; i < count; ++i)
      if ((rc = launch(i, 1))) break;
  }
  return rc;
}
}  // namespace device

static Queue* CreateQueue(void* pool, int64_t page_tokens, bool batched,
                          const uint64_t* ptrs, int64_t layers, int64_t width,
                          int64_t capacity, int device, int batch,
                          const uint64_t* streams, const uint64_t* scratch,
                          int64_t bytes, int depth) {
  if (depth < 1 || depth > kMaxDepth) return nullptr;
  if (!streams || layers <= 0 || width <= 0 || width > 65536 || capacity <= 0 ||
      batch < 1 || batch > kBatch || !streams[0] || !streams[1] ||
      streams[0] == streams[1])
    return nullptr;
  if (!pool &&
      (!ptrs || !scratch || layers > 64 || bytes < layers * width * kBlock ||
       !scratch[0] || !scratch[1] || scratch[0] == scratch[1]))
    return nullptr;
  try {
    device::Transfer op;
    if (!pool) std::memcpy(op.ptrs, ptrs, layers * sizeof(uint64_t));
    op.pool = pool;
    op.page_tokens = page_tokens;
    op.batched = batched;
    op.layers = layers;
    op.width = width;
    op.capacity = capacity;
    op.device = device;
    op.scratch_bytes = bytes;
    const char* trace = std::getenv("CASCADEKV_DEVICE_TRACE");
    op.trace = scratch && trace && std::strcmp(trace, "1") == 0;
    return device::start_queue(op, device, batch, depth, streams,
                               pool ? nullptr : scratch);
  } catch (...) {
    return nullptr;
  }
}

extern "C" Queue* cascadekv_mla_queue_create_pipelined(
    const uint64_t* ptrs, int64_t layers, int64_t width, int64_t capacity,
    int device, int batch, const uint64_t* streams, const uint64_t* scratch,
    int64_t bytes, int depth) {
  return CreateQueue(nullptr, 0, true, ptrs, layers, width, capacity, device,
                     batch, streams, scratch, bytes, depth);
}

extern "C" Queue* cascadekv_cross_queue_create_pipelined(
    void* pool, int64_t layers, int64_t width, int64_t capacity, int device,
    int batch, const uint64_t* streams, int64_t page_tokens, int batched,
    int depth) {
  if (!pool || page_tokens <= 0) return nullptr;
  return CreateQueue(pool, page_tokens, batched, nullptr, layers, width,
                     capacity, device, batch, streams, nullptr, 0, depth);
}

}  // namespace cascadekv
