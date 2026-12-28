// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ckv/io.h>
#include <ckv/metadata.h>

#include <cstdint>

namespace cascadekv {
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
  int64_t queued, start, burst, ready;
  struct {
    int64_t queued, start, completed;
    int status;
  } gpu;
  bool joined;
};

// Valid on the NVMe owner until the next call to lane_drive().
const std::vector<ckv::Ticket>& completed_reads(const Lane* lane);

// The caller owns the client, host regions and GPU pools through finish().
// A single thread drives each client. parts=0 waits for a CPU barrier.
// When requested, finish() returns one row for each transferred piece.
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
int cascadekv_lane_peak_reads(Lane* l);
int cascadekv_lane_wait_cpu(Lane* l, Request* r);
int cascadekv_lane_finish(Lane* l, Request* r, Row* rows, int cancel);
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
}
}  // namespace cascadekv
