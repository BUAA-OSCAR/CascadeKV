// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

struct ckv_io;
using ckv_io_t = struct ckv_io;
constexpr unsigned CKV_IO_BURST = 128;
constexpr unsigned CKV_MAX_INFLIGHT = 256;
constexpr uint64_t CKV_WRITE_REGION = 2;
#ifdef CKV_URING
// Opaque request IDs retain this bit through completion. A waiting MLA
// consumer holds a tracking record but no physical read credit.
constexpr uint64_t CKV_MLA_WAITER = uint64_t{1} << 63;
#endif
struct ckv_layout {
  uint64_t block_bytes, io_unit_size, capacity_bytes;
  bool replicated;
  int core = -1;
  void* shared_base = nullptr;
  uint64_t shared_bytes = 0, chunk_bytes = 0;
  void* write_base = nullptr;
  uint64_t write_bytes = 0;
  uint32_t read_qd = 0;
#ifdef CKV_URING
  uint64_t slot_bytes = 0;
  uint64_t kbudget_bytes = 0;
  bool mla_restore_high_priority = false;
  bool global_heads = false, single_mla = false, pages = false;
  uint64_t private_staging = 0;
  bool mla_primary_only = false;
#endif
};
struct ckv_result {
  uint64_t request_id;
  int status;
  uint64_t completed_bytes;
  bool joined = false;
};

// One engine per process. Submission and polling belong to a single thread.
// Use the shard extent ID supplied by ckv-meta. Zero is reserved for staging hits.
extern "C" {
int ckv_open(const char* profile, uint32_t rank, uint32_t ranks,
             const char* pool, ckv_io_t**);
uint64_t ckv_read_bytes(ckv_io_t*);
int ckv_maintain(ckv_io_t*);
#ifdef CKV_URING
// The worker serializes map/unmap and holds one mapping through H2D.
int ckv_split_map(ckv_io_t*, uint64_t ref, void** addr);
int ckv_split_unmap(ckv_io_t*, uint64_t ref);
void ckv_write_pressure(ckv_io_t*, bool high_water, bool drain);
// Single-owner counters, in application SQEs (not hardware commands).
struct ckv_uring_stats {
  uint64_t reads = 0, writes = 0, completed = 0;
  unsigned outstanding = 0, peak = 0;
};
ckv_uring_stats ckv_uring_counters(ckv_io_t*);
#endif
void ckv_close(ckv_io_t*);
int ckv_get_layout(ckv_io_t*, ckv_layout*);
int ckv_alloc(ckv_io_t*, uint64_t bytes, void** host, uint64_t* region);
int ckv_free(ckv_io_t*, uint64_t region);
int ckv_read(ckv_io_t*, uintptr_t block, uint64_t region, uint64_t offset,
             uint64_t pos, uint64_t bytes, uint64_t* id);
int ckv_write(ckv_io_t*, uintptr_t block, uint64_t region, uint64_t offset,
              uint64_t pos, uint64_t bytes, uint64_t* id);
int ckv_poll(ckv_io_t*, ckv_result*, uint32_t limit);
}
