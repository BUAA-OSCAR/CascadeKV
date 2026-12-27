// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ckv/io.h>
#include <ckv/metadata.h>

#include <cstdint>

namespace cascadekv {
struct Result {
  int64_t id, status, copies, queued, dequeued, start, submitted, recorded;
  int64_t completed, size, index;
};

static_assert(sizeof(Result) == 11 * sizeof(int64_t));

struct Queue;
struct Lane;
struct Request;
struct Region {
  uint64_t host, ref, offset;
};
struct Input {
  uint64_t block_id, bytes, start, tokens, skip;
  // Shared D2H source for staging hits, or a replicated MLA read destination.
  Region window{};
  uint64_t chunk_bytes = 0;
  ckv::Ticket disk_pin{};
};
struct Row {
  int64_t queued, active, start, submitted, burst, observed, ready;
  Result gpu;
  bool joined;
};
static_assert(sizeof(Row) == 19 * sizeof(int64_t));

struct FenceTiming {
  int64_t wait_start, stream;
};

struct Profile {
  int64_t dma_ns, scatter_ns, notified, entered, awake, collected;
  int64_t poll_start_gap, foreign_count, mixed, retries;
};
static_assert(sizeof(Profile) == 10 * sizeof(int64_t));

struct Summary {
  int64_t first_read, io_end, gpu_start, gpu_end, copies, batches, bytes;
};

// Valid on the NVMe owner until the next call to lane_drive().
const std::vector<ckv::Ticket>& completed_reads(const Lane* lane);

#ifdef CKV_URING
// Configure once before publishing the lane to the I/O owner.
void set_read_budget(Lane* lane, uint64_t bytes);
#endif

// The caller owns the client, host regions and GPU pools through the last
// finish. A single thread drives each NVMe client. Supply
// CKV_IO_BURST entries to drive() for completions that belong to
// other operations. Split uses parts=0 for the CPU barrier and parts>0 for
// streaming. The caller joins both ranks between wait_cpu() and finish() for a
// barrier. Split updates the input lengths and skips in place. For n blocks,
// optional output arrays passed to finish() require n * max(1, parts) entries.
extern "C" {
Lane* cascadekv_lane_create(ckv_io_t* client, const Region* slots, int count,
                            unsigned read_qd);
Lane* cascadekv_lane_create_serial(ckv_io_t* client, const Region* slots,
                                   int count);
void cascadekv_lane_destroy(Lane* lane);
int cascadekv_lane_slot(Lane* l, int index);
// Use precomputed per-block skips for a batch of independent requests.
Request* cascadekv_lane_restore(int parts, Lane* l, Queue* q,
                                const Input* items, int n, const int64_t* map,
                                int64_t len);
void cascadekv_lane_abort(Lane* l);
Request* cascadekv_lane_split(int parts, Lane* l, Queue* q, Input* items, int n,
                              const int64_t* map, int64_t len, uint64_t unit,
                              uint64_t capacity, uint64_t cached);
int cascadekv_lane_peak_reads(Lane* l);
int cascadekv_lane_wait_cpu(Lane* l, Request* r);
int cascadekv_lane_finish(Lane* l, Request* r, Row* rows, FenceTiming* timing,
                          Profile* profiles, Summary* total, int cancel);
void cascadekv_lane_kick(Lane* l);
int cascadekv_lane_busy(Lane* l);
int cascadekv_lane_drive(Lane* l, ckv_result* other, int idle,
                         WritePressure pressure = WritePressure::Normal);
Queue* cascadekv_mla_queue_create_pipelined(const uint64_t* ptrs,
                                            int64_t layers, int64_t width,
                                            int64_t capacity, int device,
                                            int batch, const uint64_t* streams,
                                            const uint64_t* scratch,
                                            int64_t bytes, int depth);
Queue* cascadekv_cross_queue_create_pipelined(void* pool, int64_t layers,
                                              int64_t width, int64_t capacity,
                                              int device, int batch,
                                              const uint64_t* streams,
                                              int64_t page_tokens, int batched,
                                              int depth);
void cascadekv_queue_destroy(Queue* q);
void cascadekv_mla_queue_destroy(Queue* q);  // Legacy ABI.
}
}  // namespace cascadekv
