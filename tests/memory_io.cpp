// SPDX-License-Identifier: Apache-2.0
// Per-rank, process-local media for real accelerator tests without NVMe.
#include "ckv/flight.h"
#include "ckv/io.h"
#include "ckv/profile.h"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <vector>

#ifdef CKV_MALLOC_BDEV
#include "malloc_bdev.h"
#endif

namespace {
void* allocate(size_t bytes) {
#ifdef CKV_MALLOC_BDEV
  return spdk_dma_malloc(bytes, 4096, nullptr);
#else
  return std::aligned_alloc(4096, bytes);
#endif
}
void release(void* data) {
#ifdef CKV_MALLOC_BDEV
  if (data) spdk_dma_free(data);
#else
  std::free(data);
#endif
}
}  // namespace

struct ckv_io {
  ckv_layout layout{};
  char* staging = nullptr;
  size_t size = 0;
#ifdef CKV_MALLOC_BDEV
  MallocBdev disk;
#else
  std::vector<std::vector<char> > blocks;
#endif
  std::deque<ckv_result> done;
  uint64_t serial = 0;
  std::atomic<uint64_t> read_bytes{0};
  ~ckv_io() {
    release(staging);
    release(layout.write_base);
  }

  int submit(bool write, uintptr_t block, uint64_t region, uint64_t offset,
             uint64_t pos, uint64_t n, uint64_t* id) {
    const bool window = region == CKV_WRITE_REGION;
    auto* host = window ? static_cast<char*>(layout.write_base) : staging;
    auto limit = window ? layout.write_bytes : size;
    if (!block || block > layout.capacity_bytes / layout.block_bytes ||
        (!window && region != 1) || offset > limit || n > limit - offset ||
        pos > layout.block_bytes || n > layout.block_bytes - pos)
      return -EINVAL;
    *id = ++serial;
#ifdef CKV_MALLOC_BDEV
    int rc = disk.transfer(write, block, pos, host + offset, n, *id, done);
    if (rc) return rc;
#else
    auto& storage = blocks[block - 1];
    if (write) {
      storage.resize(layout.block_bytes);
      std::memcpy(storage.data() + pos, host + offset, n);
    } else {
      if (storage.empty()) return -EIO;
      std::memcpy(host + offset, storage.data() + pos, n);
    }
    done.push_back({*id, 0, n});
#endif
    if (!write) read_bytes += n;
    return 0;
  }
};

int ckv_open(const char* path, uint32_t rank, uint32_t ranks, const char*,
             ckv_io_t** out) {
  auto cfg = ckv::Profile::load(path);
  if (rank >= ranks || cfg.ranks != ranks || cfg.replicated ||
      cfg.devices != std::vector<std::string>{"ffff:ff:1f.7"})
    return -EINVAL;
  auto io = std::make_unique<ckv_io>();
  auto& m = io->layout;
  m.io_unit_size = 4096;
  m.block_bytes = cfg.block_bytes;
  m.chunk_bytes = cfg.chunk_bytes();
  m.read_qd = cfg.read_qd;
  m.mla_restore_high_priority = cfg.mla_restore_high_priority;
  m.mla_batch_dma = cfg.mla_batch_dma;
  m.kbudget_bytes = cfg.kbudget_bytes;
  m.single_mla = cfg.single_mla();
  m.pages = cfg.pages();
  // Each worker has a private test device. Keep the global extent and
  // staging IDs from ckv-meta so rank-local I/O uses the normal mapping.
  m.capacity_bytes = cfg.extent_count() * cfg.block_bytes;
  m.private_staging = cfg.private_staging;
  m.write_bytes = cfg.write_slots() * cfg.block_bytes * ranks;
#ifdef CKV_MALLOC_BDEV
  io->disk.init(cfg, rank);
#else
  io->blocks.resize(cfg.extent_count());
#endif
  m.write_base = allocate(m.write_bytes);
  if (!m.write_base) return -ENOMEM;
  *out = io.release();
  return 0;
}
void ckv_close(ckv_io_t* c) {
  delete c;
}
int ckv_maintain(ckv_io_t* c) {
#ifdef CKV_MALLOC_BDEV
  c->disk.bind();
#else
  (void)c;
#endif
  return 0;
}
int ckv_get_layout(ckv_io_t* c, ckv_layout* m) {
  *m = c->layout;
  return 0;
}
uint64_t ckv_read_bytes(ckv_io_t* c) {
  return c->read_bytes.load();
}
int ckv_alloc(ckv_io_t* c, uint64_t bytes, void** host, uint64_t* region) {
  c->staging = static_cast<char*>(allocate(bytes));
  if (!c->staging) return -ENOMEM;
  c->size = bytes;
  *host = c->staging;
  *region = 1;
  return 0;
}
int ckv_free(ckv_io_t* c, uint64_t) {
  release(c->staging);
  c->staging = nullptr;
  return 0;
}
int ckv_read(ckv_io_t* c, uintptr_t block, uint64_t region, uint64_t offset,
             uint64_t pos, uint64_t n, uint64_t* id) {
  return c->submit(false, block, region, offset, pos, n, id);
}
int ckv_write(ckv_io_t* c, uintptr_t block, uint64_t region, uint64_t offset,
              uint64_t pos, uint64_t n, uint64_t* id) {
  return c->submit(true, block, region, offset, pos, n, id);
}
int ckv_poll(ckv_io_t* c, ckv_result* out, uint32_t limit, WritePressure) {
#ifdef CKV_MALLOC_BDEV
  c->disk.poll_disk();
#endif
  uint32_t n = 0;
  while (n < limit && !c->done.empty()) {
    out[n++] = c->done.front();
    c->done.pop_front();
  }
  return n;
}
