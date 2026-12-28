// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api.h"
#include "ckv/layout.h"
#include <cstdint>
#include <vector>

namespace cascadekv {
namespace ascend {
// vLLM-Ascend owns two independent tensors per layer. For MLA the
// compressed KV and positional components have different widths.
struct Layout {
  std::vector<uint64_t> pools;
  int64_t capacity;
  int width[2];
  uint32_t tp = 0, rank = 0;
};
struct Run {
  int64_t slot;
  int begin, end;
};
struct Block {
  void* host;
  const Run* runs;
  int count, tokens;
  uint64_t copies;
  uint32_t writer_tp = 0;
};
struct Mapping {
  Run runs[ckv::KVLayout::tokens];
  Block prepare(void* host, const int64_t* slots, int tokens, int skip,
                uint64_t extent = 0);
};
int copy(const Layout& layout, Block& block, uint64_t offset, uint64_t size,
         aclrtMemcpyKind kind, device::Stream stream);
}  // namespace ascend
}  // namespace cascadekv
