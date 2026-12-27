// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

struct TransferBlock {
  const void* host;
  const int64_t* slots;
  int64_t tokens, skip;
  uint64_t copies;
#ifdef CKV_URING
  uint32_t writer_tp = 0;  // zero for local staging hits and legacy layouts
#endif
};
struct TransferRange {
  uint64_t offset, bytes;
};
