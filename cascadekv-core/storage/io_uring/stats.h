// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/io.h"

// Counts physical SQEs only. Read from the queue owner.
struct ckv_uring_stats {
  uint64_t reads = 0, writes = 0, completed = 0;
  unsigned outstanding = 0, peak = 0;
};
ckv_uring_stats ckv_uring_counters(ckv_io_t*);
