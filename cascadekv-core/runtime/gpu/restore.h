// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "backend.h"
#include "cross_layer.h"
#include "mla.h"
#include "page_dma.h"

namespace cascadekv::device {
inline int restore_batch(const Transfer& t, TransferBlock* b,
                         const TransferRange* ranges, int count, Stream stream,
                         void* scratch) {
  if (t.pool) {
    // The pool already spans all layers. Reuse the page-major planner
    // and place one event after all the copies in this batch.
    auto copy =
        t.batched ? cascadekv_cross_layer_dma_batch : cascadekv_cross_layer_dma;
    for (int i = 0; i < count; ++i) {
      if (t.page_tp && reshard(b[i], t.page_tp)) {
        int rc = restore_pages(t.pool, b[i], ranges[i], t.page_tokens,
                               t.page_tp, t.rank, t.capacity, t.layers, t.width,
                               t.device, stream);
        if (rc) return rc;
        continue;
      }
      if (ranges[i].bytes < 2ull * t.layers * t.width * b[i].tokens) {
        int rc = cascadekv_cross_layer_dma_range(
            t.pool, const_cast<void*>(b[i].host), b[i].slots, t.layers,
            b[i].tokens, t.width, t.capacity, t.page_tokens, b[i].skip, 1,
            t.device, stream, &b[i].copies, ranges[i].offset, ranges[i].bytes,
            t.batched);
        if (rc) return rc;
        continue;
      }
      int status =
          copy(t.pool, const_cast<void*>(b[i].host), b[i].slots, t.layers,
               b[i].tokens, t.width, t.capacity, t.page_tokens, b[i].skip, 1,
               t.device, stream, &b[i].copies);
      if (status) return status;
    }
    return 0;
  }

  auto launch = [&](int i, int n) {
    return RestoreMla(t.ptrs, b + i, n, t.layers, t.width, t.capacity, t.device,
                      stream, scratch, t.scratch_bytes, ranges + i,
                      t.mla_batch_dma);
  };
  int rc = launch(0, count);
  if (rc == -1) {
    // The batch contains aliases. Preserve FIFO order on this stream.
    for (int i = 0; i < count; ++i)
      if ((rc = launch(i, 1))) break;
  }
  return rc;
}
}  // namespace cascadekv::device
