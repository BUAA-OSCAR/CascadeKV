// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../device.h"
#include "api.h"
#include "copy.h"

namespace cascadekv::device {
using Block = ascend::Block;
using Mapping = ascend::Mapping;

struct Layout {
  ascend::Layout planes;
  bool mla = false;
  uint64_t bytes = 0;
  static constexpr bool scratch = false;
  static constexpr int restore_streams() { return kMaxStreams; }
  static constexpr bool needs_device_fence() { return false; }
  void init(const Geometry& g);
  void configure(const Geometry&, const ckv::KVLayout&);
  int restore_stream(Stream*, const Geometry&, const void* probe);
  Queue* open(const Geometry& g, const uint64_t* streams, const uint64_t*,
              HostBuffers = {}) const;
  int save(const Geometry&, const Op&, const int64_t* map, void* dst,
           Stream stream) const;
};

struct Transfer {
  const ascend::Layout* layout;
  uint64_t token_bytes() const {
    return (layout->width[0] + layout->width[1]) * (layout->pools.size() / 2);
  }
  int submit(Block*, const TransferRange*, int, Stream, void*) const;
};
}  // namespace cascadekv::device
