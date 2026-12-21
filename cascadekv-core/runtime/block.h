// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

struct TransferBlock {
  const void* host;
  const int64_t* slots;
  int64_t tokens, skip;
  uint64_t copies;
};
struct TransferRange {
  uint64_t offset, bytes;
};
