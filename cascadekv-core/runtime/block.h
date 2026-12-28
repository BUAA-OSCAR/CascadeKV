// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

struct TransferBlock {
  const void* host;
  const int64_t* slots;
  int64_t tokens, skip;
  uint64_t copies;
  uint32_t writer_tp = 0;  // zero for staging hits and MLA
};
struct TransferRange {
  uint64_t offset, bytes;
};
