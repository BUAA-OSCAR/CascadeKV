// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../device.h"
#include "api.h"
#include "plane_transfer.h"
#include "ckv/layout.h"
#include <algorithm>

namespace cascadekv::device {
using Block = TransferBlock;
struct Mapping {
  int64_t slots[kBlock];
  Block prepare(void* host, const int64_t* map, int64_t tokens, int64_t skip,
                uint64_t extent) {
    std::copy_n(map, tokens, slots);
    return {host, slots, tokens, skip, 0, ckv::KVLayout::writer_tp(extent)};
  }
};

struct Layout {
  bool mla = false;
  uint64_t bytes = 0;
  int shards = 0, shard = 0;
  bool scratch = false;
  PlaneRestore policy = PlaneRestore::Dma;
  bool gather = false;
  uint64_t scratch_bytes() const { return scratch ? bytes : 0; }
  bool high_priority = true, batch_dma = false;
  static constexpr bool needs_device_fence() { return false; }
  void init(const Geometry& g);
  void configure(const Geometry&, const ckv::KVLayout&);
  int restore_stream(Stream*, const Geometry&, const void* probe);
  int restore_streams() const { return mla && !scratch ? 1 : kMaxStreams; }
  static int probe_batch_dma(const void* pinned, Stream stream, bool& fallback);
  int probe_mla_dma(const void* pinned, Stream stream) {
    return probe_batch_dma(pinned, stream, scratch);
  }
  Queue* open(const Geometry&, const uint64_t* streams,
              const uint64_t* scratch_ids, HostBuffers buffers = {}) const;
  int save(const Geometry&, const Op&, const int64_t* map, void* dst,
           Stream stream) const;
};

struct Transfer {
  uint64_t ptrs[64]{};
  void* pool = nullptr;
  const uint64_t* planes = nullptr;  // borrowed from the worker's Geometry
  int64_t layers, width, capacity, page_tokens, scratch_bytes;
  int device;
  bool batched;
  bool mla_batch_dma = false;
  PlaneRestore policy = PlaneRestore::Auto;
  int page_tp = 0, rank = 0;
  uint64_t token_bytes() const {
    return layers * width * (pool || planes ? 2 : 1);
  }
  int submit(TransferBlock*, const TransferRange*, int, Stream, void*) const;
};
}  // namespace cascadekv::device
