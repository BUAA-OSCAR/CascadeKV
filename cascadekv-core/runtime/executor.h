// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "backend.h"

namespace cascadekv::device {
// A backend with its own completion mechanism can drive the ready queue.
// The lane owns each block and mapping until its job is completed once.
struct TransferJob {
  void* token = nullptr;
  Block block{};
  TransferRange range{};
  int64_t start = 0;
  bool first_chunk = true;  // First dequeued, regardless of byte offset.
  Event ready = nullptr;    // First dispatch of this request only.
};
struct JobQueue {
  void* owner;
  bool (*take)(void*, TransferJob&, bool wait);
  void (*complete)(const TransferJob&, int64_t end, int status);
};
using Executor = void (*)(const Transfer&, Stream, const JobQueue&);
Queue* start_queue(const Transfer&, int device, int batch, int depth,
                   const uint64_t* streams, const uint64_t* scratch,
                   int stream_count = kMaxStreams, Executor run = nullptr);
}  // namespace cascadekv::device
