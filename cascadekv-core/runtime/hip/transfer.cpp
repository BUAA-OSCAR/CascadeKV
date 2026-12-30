// SPDX-License-Identifier: Apache-2.0
#include "backend.h"
#include "cross_layer.h"
#include "mla.h"
#include "page_layout.h"

namespace cascadekv {
namespace device {
int Layout::save(const Geometry& g, const Op& op, const int64_t*, void* output,
                 Stream stream) const {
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
}  // namespace cascadekv
