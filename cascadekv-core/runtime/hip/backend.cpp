// SPDX-License-Identifier: Apache-2.0
#include "backend.h"
#include "mla.h"
#include <json-c/json.h>
#include <memory>
#include <cstdio>
#include <string>
#include <stdexcept>
#include <vector>

// Gather into the existing snapshot ring on the producing stream before
// the worker hands it off to its D2H stream. No scatter kernel required.
int GatherSnapshot(const uint64_t* pools, bool mla, int layers, int width,
                   int page, const uint32_t* pages, void* output,
                   hipStream_t stream) {
  if (!pools || !pages || !output || layers <= 0 || width <= 0 ||
      page < 16 || cascadekv::kBlock % page) return hipErrorInvalidValue;
  const size_t bytes = size_t(width) * page * (mla ? 1 : layers * 2);
  const int count = cascadekv::kBlock / page;
  struct Plan {
    std::vector<void*> dst, src;
    std::vector<size_t> sizes;
  };
  thread_local Plan plan;
  plan.src.clear();
  plan.dst.clear();
  plan.sizes.clear();
  for (int l = 0; l < (mla ? layers : 1); ++l) {
    for (int p = 0; p < count;) {
      int end = p + 1;
      while (end < count && pages[end] == pages[end - 1] + 1) ++end;
      plan.src.push_back(reinterpret_cast<char*>(pools[l]) + pages[p] * bytes);
      plan.dst.push_back(static_cast<char*>(output) + (l * count + p) * bytes);
      plan.sizes.push_back((end - p) * bytes);
      p = end;
    }
  }
  return dma::issue(plan.dst.data(), plan.src.data(), plan.sizes.data(),
                    plan.sizes.size(), stream);
}

namespace cascadekv::device {
void Layout::init(const Geometry& g) {
  mla = g.mla || g.pools.size() > 1;
  if (g.pools.empty() || (mla && int(g.pools.size()) != g.layers))
    throw std::invalid_argument("bad HIP KV pools");
  bytes = uint64_t(g.layers) * g.width * kBlock * (mla ? 1 : 2);
}

void Layout::configure(const Geometry& g, const ckv::KVLayout&) {
  if (g.width % 16 || (mla && (g.layers > 64 || g.width > 65536)))
    throw std::invalid_argument("invalid HIP KV row width or layer count");
}

int Layout::probe_mla_dma(const void* pinned, Stream stream) {
  if (!pinned || !stream) return hipErrorInvalidValue;
  void* tmp = nullptr;
  int rc = allocate(&tmp, 32);
  if (rc) return rc;
  auto* host = static_cast<char*>(const_cast<void*>(pinned));
  void* src[] = {host, host + 16};
  void* dst[] = {static_cast<char*>(tmp) + 16, tmp};
  size_t sizes[] = {16, 16};
  rc = dma::issue(dst, src, sizes, 2, stream);
  const int sync = drain(stream);
  const int freed = release(tmp);
  return rc ? rc : (sync ? sync : freed);
}

// Restore policy is local to the worker. It does not affect on-disk bytes,
// the metadata protocol or the scheduler. Read it once at worker startup.
static void configure_restore(Layout& layout, const Geometry& g) {
  if (g.profile.empty()) {
    layout.scratch = layout.mla && !layout.batch;
    layout.scatter_streams = 1;
    return;
  }
  std::unique_ptr<json_object, decltype(&json_object_put)> root(
      json_object_from_file(g.profile.c_str()), json_object_put);
  if (!json_object_is_type(root.get(), json_type_object))
    throw std::invalid_argument("invalid HIP worker profile");
  json_object *batch = nullptr, *streams = nullptr;
  const bool explicit_batch =
      json_object_object_get_ex(root.get(), "mla_batch_dma", &batch);
  if (explicit_batch && layout.mla &&
      (!json_object_is_type(batch, json_type_boolean) ||
       bool(json_object_get_boolean(batch)) != layout.batch))
    throw std::invalid_argument("MLA policy changed during worker startup");
  const bool explicit_streams =
      json_object_object_get_ex(root.get(), "hip_mla_scatter_streams", &streams);
  int64_t count = 0;
  if (explicit_streams) {
    if (!json_object_is_type(streams, json_type_int))
      throw std::invalid_argument("expected integer hip_mla_scatter_streams");
    count = json_object_get_int64(streams);
    if (count < 0 || count > kMaxStreams)
      throw std::invalid_argument("hip_mla_scatter_streams must be 0, 1 or 2");
    if (count && (!layout.mla || (explicit_batch && layout.batch)))
      throw std::invalid_argument("HIP scatter requires MLA with batch DMA off");
  } else if (layout.mla && !explicit_batch) {
    // The shared profile default follows CUDA. Choose the HIP default here.
    layout.batch = model_name(g.device).find("MI210") == std::string::npos;
    count = layout.batch ? 0 : 1;
  }
  // A zero stream count used to select per-copy submissions. Treat old
  // profiles as single-stream scatter unless they explicitly request DMA.
  if (count) layout.batch = false;
  layout.scratch = layout.mla && !layout.batch;
  layout.scatter_streams = count == 2 ? 2 : 1;
}

int Layout::restore_stream(Stream* stream, const Geometry& g,
                           const ckv::WorkerPlan& plan, const void* probe) {
  if (probe) {
    batch = !mla || plan.mla_batch_dma;
    configure_restore(*this, g);
  }
  int priority = 0;
  int rc = mla && plan.mla_restore_high_priority
               ? create_high_priority_stream(stream, &priority)
               : create_stream(stream);
  if (rc || !probe) return rc;
  if (batch && (rc = probe_mla_dma(probe, *stream))) {
    // Only the startup probe may fall back. Never replay live descriptors.
    if (!mla || rc != hipErrorNotSupported) return rc;
    (void)hipGetLastError();
    batch = false;
    scratch = true;
    scatter_streams = 1;
  }
  const int depth = restore_streams() == 1 ? kMlaBatchDepth :
      (g.async && !mla ? 1 : kDualStreamDepth);
  std::fprintf(stderr, "CascadeKV HIP rank %d %s restore=%s priority=%d "
               "streams=%d depth=%d scratch_bytes=%lu\n", g.rank,
               mla ? "MLA" : "GQA", scratch ? "scatter" : "batch_dma",
               priority, restore_streams(), depth,
               scratch ? bytes * restore_streams() : 0);
  return 0;
}

Queue* Layout::open(const Geometry& g, const uint64_t* streams,
                    const uint64_t* scratch_ids) const {
  Transfer op{};
  op.layers = g.layers;
  op.width = g.width;
  op.device = g.device;
  int depth = kMlaBatchDepth;
  if (mla) {
    if (g.layers > 64 || g.width > 65536) return nullptr;
    std::copy(g.pools.begin(), g.pools.end(), op.ptrs);
    op.capacity = int64_t(g.blocks) * g.page;
    op.mla_batch_dma = batch;
    if (scratch) {
      if (!streams || !scratch_ids || !scratch_ids[0]) return nullptr;
      if (restore_streams() == 2) {
        if (!scratch_ids[1] || scratch_ids[1] == scratch_ids[0] ||
            streams[0] == streams[1]) return nullptr;
        depth = kDualStreamDepth;
      }
      op.scratch_bytes = bytes;
    }
  } else {
    op.page_tp = g.ranks;
    op.rank = g.rank;
    op.batched = true;
    op.pool = reinterpret_cast<void*>(g.pools[0]);
    op.page_tokens = g.page;
    op.capacity = g.blocks;
    depth = g.async ? 1 : kDualStreamDepth;
  }
  return start_queue(op, g.device, kBatch, depth, streams,
                     scratch ? scratch_ids : nullptr, restore_streams());
}
}  // namespace cascadekv::device
