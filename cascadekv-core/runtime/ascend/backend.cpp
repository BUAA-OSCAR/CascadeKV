// SPDX-License-Identifier: Apache-2.0
#include "backend.h"
#include <algorithm>
#include <stdexcept>

namespace cascadekv::device {
void Layout::init(const Geometry& g) {
  mla = g.mla;
  if (g.value_width < 1 || g.value_width > 65536 || g.width > 65536 ||
      g.pools.size() != 2 * size_t(g.layers) ||
      std::find(g.pools.begin(), g.pools.end(), 0) != g.pools.end())
    throw std::invalid_argument("expected separate Ascend KV planes");
  planes = {g.pools, int64_t(g.blocks) * g.page, {g.width, g.value_width}};

  bytes = uint64_t(g.layers) * (g.width + g.value_width) * kBlock;
}

void Layout::configure(const Geometry& g, const ckv::KVLayout& kv) {
  if (kv.pages()) {
    planes.tp = kv.ranks;
    planes.rank = g.rank;
  }
}

int Layout::restore_stream(Stream* stream, const Geometry&,
                           const ckv::WorkerPlan&, const void*) {
  return create_stream(stream);
}

Queue* Layout::open(const Geometry& g, const uint64_t* streams,
                    const uint64_t*) const {
  return start_queue({&planes}, g.device, kBatch, kDualStreamDepth, streams,
                     nullptr);
}

int Layout::save(const Geometry&, const Op&, const int64_t* map, void* dst,
                 bool snapshot, Stream stream) const {
  ascend::Mapping mapping;
  auto block = mapping.prepare(dst, map, kBlock, 0);
  auto kind =
      snapshot ? ACL_MEMCPY_DEVICE_TO_DEVICE : ACL_MEMCPY_DEVICE_TO_HOST;
  return ascend::copy(planes, block, 0, bytes, kind, stream);
}

int Transfer::submit(Block* b, const TransferRange* ranges, int count,
                     Stream stream, void*) const {
  for (int i = 0; i < count; ++i) {
    int rc = ascend::copy(*layout, b[i], ranges[i].offset, ranges[i].bytes,
                          ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (rc) return rc;
  }
  return 0;
}
}  // namespace cascadekv::device
