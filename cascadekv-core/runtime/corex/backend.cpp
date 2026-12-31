// SPDX-License-Identifier: Apache-2.0
#include "backend.h"
#include "../executor.h"
#include "ckv/config.h"
#include "cross_layer.h"
#include "mla.h"
#include "page_layout.h"
#include "plane_dma.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace cascadekv {
extern "C" Queue* cascadekv_mla_queue_create_pipelined(
    const uint64_t* ptrs, int64_t layers, int64_t width, int64_t capacity,
    int device, int batch, const uint64_t* streams, const uint64_t* scratch,
    int64_t bytes, int depth);

namespace device {
void Layout::init(const Geometry& g) {
  mla = g.mla;
  // Tensor count alone cannot distinguish MLA from separate K/V planes.
  const bool separate = g.layout == DeviceLayout::SeparateKV;
  const size_t expected = mla ? g.layers : (separate ? 2 * g.layers : 1);
  if ((mla && separate) || g.pools.size() != expected ||
      std::find(g.pools.begin(), g.pools.end(), 0) != g.pools.end())
    throw std::invalid_argument("invalid COREX KVCache layout");

  bytes = uint64_t(g.layers) * g.width * kBlock * (mla ? 1 : 2);
  scratch = mla;
  if (!mla && (!separate || g.layers > kMaxPlaneLayers)) return;
  if (separate)
    for (auto addr : g.pools)
      if (addr % 16) return;

  auto json = ckv::read_profile_json(g.profile.c_str());
  ckv::Config cfg{json.get()};
  if (mla) {
    if (cfg.has("mla_restore_high_priority"))
      high_priority = cfg.flag("mla_restore_high_priority");
    if (cfg.has("mla_batch_dma")) batch_dma = cfg.flag("mla_batch_dma");
    return;
  }
  const std::string mode =
      cfg.has("corex_restore") ? cfg.text("corex_restore") : "auto";
  if (mode == "auto") policy = PlaneRestore::Auto;
  else if (mode == "staged") policy = PlaneRestore::Staged;
  else if (mode == "dma") policy = PlaneRestore::Dma;
  else
    throw std::invalid_argument("corex_restore expects auto, dma or staged");
  gather = !cfg.has("corex_gather") || cfg.flag("corex_gather");
  const auto tile = uint64_t(g.page) * g.width;
  // Reserve a block if any range can use scatter. Dispatch still uses the
  // actual live range of each chunk after trimming skipped pages.
  scratch = choose_restore(policy, tile, bytes) == PlaneRestore::Staged;
  std::fprintf(stderr, "CascadeKV rank %d COREX policy=%s gather=%s "
               "tile=%lu nonbatch_scratch_per_stream=%lu\n",
               g.rank, mode.c_str(), gather ? "sm" : "dma", tile, scratch_bytes());
}

void Layout::configure(const Geometry& g, const ckv::KVLayout& kv) {
  shards = kv.shards();
  shard = kv.shard(g.rank);
  if (g.width % 16)
    throw std::invalid_argument("COREX KV rows must be 16-byte aligned");
  if (kv.single_mla() && (g.layers > 64 || g.width > 65536))
    throw std::invalid_argument(
        "COREX MLA supports up to 64 layers and 64 KiB per row");
}

int Layout::restore_stream(Stream* stream, const Geometry& g,
                           const void* probe) {
  int priority = 0;
  int rc = mla && high_priority ? create_high_priority_stream(stream, &priority)
                                : create_stream(stream);
  if (rc || !probe) return rc;
#ifdef CKV_COREX_BATCH_API
  if (!mla && g.layout == DeviceLayout::SeparateKV &&
      policy == PlaneRestore::Auto) {
    bool fallback = true;
    rc = probe_batch_dma(probe, *stream, fallback);
    if (rc) return rc;
    if (!fallback) {
      policy = PlaneRestore::Batch;
      scratch = false;
      std::fprintf(stderr, "CascadeKV rank %d COREX restore=batch_dma\n", g.rank);
    }
  }
#endif
  if (!mla) return rc;
  if (batch_dma) {
    rc = probe_mla_dma(probe, *stream);
    if (rc) return rc;
  }
  std::fprintf(
      stderr,
      "CascadeKV rank %d MLA restore=%s priority=%d scratch_bytes=%lu "
      "streams=%d depth=%d\n",
      g.rank, scratch ? "scatter" : "batch_dma", priority,
      scratch ? restore_streams() * bytes : 0, restore_streams(),
      scratch ? kDualStreamDepth : kMlaBatchDepth);
  return 0;
}

// Decide once before opening the queue. Never replay an in-flight restore.
int Layout::probe_batch_dma(const void* pinned, Stream stream, bool& fallback) {
  fallback = true;
  if (!pinned || !stream) return cudaErrorInvalidValue;
#ifndef CKV_COREX_BATCH_API
  return cudaSuccess;  // Keep the scatter path and its scratch allocation.
#else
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
  fallback = unsupported;
  return cudaSuccess;
#endif
}

Queue* Layout::open(const Geometry& g, const uint64_t* stream_ids,
                    const uint64_t* scratch_ids, HostBuffers) const {
  // During async prefill, let vLLM's small block-table copies run between
  // KV batches. Each cross-layer stream waits for its own batch to finish.
  const int cross_depth = g.async ? 1 : kDualStreamDepth;
  if (mla && !scratch) {
    if (g.layers > 64 || g.width > 65536) return nullptr;
    Transfer op{};
    std::copy(g.pools.begin(), g.pools.end(), op.ptrs);
    op.layers = g.layers;
    op.width = g.width;
    op.capacity = int64_t(g.blocks) * g.page;
    op.device = g.device;
    op.mla_batch_dma = true;
    // Keep fragmented MLA batch copies ordered on one stream per GPU.
    return start_queue(op, g.device, kBatch, kMlaBatchDepth, stream_ids,
                       nullptr, restore_streams());
  }
  if (!mla) {
    Transfer op{};
    op.page_tp = shards;
    op.rank = shard;
    op.batched = true;
    if (g.layout == DeviceLayout::SeparateKV)
      op.planes = g.pools.data();
    else
      op.pool = reinterpret_cast<void*>(g.pools[0]);
    op.page_tokens = g.page;
    op.layers = g.layers;
    op.width = g.width;
    op.capacity = g.blocks;
    op.device = g.device;
    op.policy = policy;
    op.scratch_bytes = scratch_bytes();
    return start_queue(op, g.device, kBatch, cross_depth, stream_ids,
                       scratch ? scratch_ids : nullptr);
  }
  return cascadekv_mla_queue_create_pipelined(
      g.pools.data(), g.layers, g.width, int64_t(g.blocks) * g.page, g.device,
      kBatch, stream_ids, scratch_ids, bytes, kDualStreamDepth);
}

int Layout::save(const Geometry& g, const Op& op, const int64_t* slots,
                 void* output, Stream stream) const {
  if (g.layout == DeviceLayout::SeparateKV) {
    if (gather)
      return corex_planes(true, g.pools.data(), g.layers, g.page, g.width,
                          slots, output, 0, bytes, 0, stream);
    uint64_t copies;
    return transfer_planes<true>(g.pools.data(), g.layers, g.page, g.width,
                                 slots, output, 0, bytes, 0, shards, shards,
                                 shard, stream, copies);
  }
  return GatherSnapshot(g.pools.data(), mla, g.layers, g.width, g.page,
                        op.pages.data(), output, stream);
}

int Transfer::submit(TransferBlock* b, const TransferRange* ranges, int count,
                     Stream stream, void* scratch) const {
  if (pool) {
    // The pool already spans all layers. Reuse the page-major planner
    // and place one event after all the copies in this batch.
    auto copy =
        batched ? cascadekv_cross_layer_dma_batch : cascadekv_cross_layer_dma;
    for (int i = 0; i < count; ++i) {
      if (page_tp && b[i].writer_tp && int(b[i].writer_tp) != page_tp) {
        int rc = restore_pages(pool, b[i], ranges[i], page_tokens, page_tp,
                               rank, capacity, layers, width, device, stream);
        if (rc) return rc;
        continue;
      }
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

  if (planes) {
    for (int i = 0; i < count; ++i) {
      auto& block = b[i];
      int rc = restore_planes(planes, layers, page_tokens, width, block,
                              ranges[i], page_tp, rank, stream, policy,
                              scratch, scratch_bytes);
      if (rc) return rc;
    }
    return 0;
  }

  auto launch = [&](int i, int n) {
    return RestoreMla(ptrs, b + i, n, layers, width, capacity, device, stream,
                      scratch, scratch_bytes, ranges + i, mla_batch_dma);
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
  if (depth < 1 || depth > kDualStreamDepth) return nullptr;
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
