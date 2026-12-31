// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../device.h"
#include "api.h"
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

struct Rdma;
struct Layout {
  std::string nic;
  int rdma_qd = 1;
  bool needs_device_fence() const { return !nic.empty(); }
  bool mla = false;
  uint64_t bytes = 0;
  int shards = 0, shard = 0;
  bool scratch = false;
  bool high_priority = true, batch_dma = false;
  void init(const Geometry& g);
  void configure(const Geometry&, const ckv::KVLayout&);
  int restore_stream(Stream*, const Geometry&, const void* probe);
  int restore_streams() const {
    return !nic.empty() || (mla && !scratch) ? 1 : kMaxStreams;
  }
  int probe_mla_dma(const void* pinned, Stream stream);
  Queue* open(const Geometry&, const uint64_t* streams,
              const uint64_t* scratch_ids, HostBuffers buffers = {}) const;
  int save(const Geometry&, const Op&, const int64_t* map, void* dst,
           Stream stream) const;
};

struct Transfer {
#ifdef CKV_RDMA
  std::shared_ptr<Rdma> rdma;
#endif
  uint64_t ptrs[64]{};
  void* pool = nullptr;
  const uint64_t* planes = nullptr;  // borrowed from the worker's Geometry
  int64_t layers, width, capacity, page_tokens, scratch_bytes;
  int device;
  bool batched;
  bool mla_batch_dma = false;
  int page_tp = 0, rank = 0;
  uint64_t token_bytes() const {
    return layers * width * (pool || planes ? 2 : 1);
  }
  int submit(TransferBlock*, const TransferRange*, int, Stream, void*) const;
};
}  // namespace cascadekv::device

namespace cascadekv {
extern "C" {
Queue* cascadekv_mla_queue_create_pipelined(const uint64_t* ptrs,
                                            int64_t layers, int64_t width,
                                            int64_t capacity, int device,
                                            int batch, const uint64_t* streams,
                                            const uint64_t* scratch,
                                            int64_t bytes, int depth);
Queue* cascadekv_cross_queue_create_pipelined(void* pool, int64_t layers,
                                              int64_t width, int64_t capacity,
                                              int device, int batch,
                                              const uint64_t* streams,
                                              int64_t page_tokens, int batched,
                                              int depth);
}
}  // namespace cascadekv
