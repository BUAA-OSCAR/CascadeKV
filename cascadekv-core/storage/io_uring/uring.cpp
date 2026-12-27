// SPDX-License-Identifier: Apache-2.0
#include "file_blob.h"
#include "stats.h"
#include <liburing.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>

namespace {
using Clock = std::chrono::steady_clock;
struct Request;
struct Completion {
  Request* parent;
  uint64_t length;
};
struct Request {
  uint64_t id, offset, size, issued = 0;
  int fd, error = 0;
  char* data;
  bool write;
  unsigned pending = 0;
  Clock::time_point queued;
  // CQEs may arrive out of order. All full SQEs share an immutable tag;
  // a short final SQE carries its own expected length until the parent drains.
  Completion full{}, tail{};
  uint32_t* fence = nullptr;
  ckv::ReadFence* pooled = nullptr;
  uint64_t flight = 0;
  bool follower = false;
  uint64_t logical = 0;
  bool busy() const { return pending || ready(); }
  bool ready() const { return !error && issued < size; }
};
struct Mapping {
  char* base = nullptr;
  uint64_t size = 0;
  void map(uint64_t length, int fd = -1, off_t offset = 0) {
    void* p =
        mmap(nullptr, length, PROT_READ | PROT_WRITE,
             (fd < 0 ? MAP_PRIVATE | MAP_ANONYMOUS : MAP_SHARED) | MAP_POPULATE,
             fd, offset);
    if (p == MAP_FAILED)
      throw std::system_error(errno, std::generic_category(), "map staging");
    base = static_cast<char*>(p);
    size = length;
    if (fd < 0) std::memset(base, 0, size);
  }
  int release() {
    if (base && munmap(base, size)) return -errno;
    base = nullptr;
    size = 0;
    return 0;
  }
  ~Mapping() { release(); }
};
}  // namespace

struct ckv_io {
  ckv::Profile cfg;
  ckv::file::Pool pool;
  const uint64_t chunk, stride;
  const uint32_t rank;
  Mapping stage, local, mla;
  std::vector<Mapping> splits;
  io_uring ring{};
  std::atomic<uint64_t> bytes{0};
  uint64_t sequence = 0;
  std::array<Request, CKV_MAX_INFLIGHT> records{};
  std::vector<Request*> free, active;
  ckv_uring_stats stats;

  unsigned writing = 0;
  int fatal = 0;

  ckv_io(ckv::Profile p, uint32_t r, const char* name)
      : cfg(std::move(p)),
        pool(cfg, name, false),
        chunk(cfg.chunk_bytes()),
        stride(cfg.slot_bytes()),
        rank(r) {
    stage.map(ckv::file::stage_bytes(cfg), pool.stage);
    if (cfg.mla_slots)
      mla.map(ckv::file::mla_span(cfg), pool.stage, ckv::file::stage_bytes(cfg) + 4096);
    if (cfg.shared_reads()) splits.resize(cfg.capacity);
    active.reserve(records.size());
    for (auto& q : records) free.push_back(&q);
    io_uring_params params{};
    params.flags = IORING_SETUP_CQSIZE;
    params.cq_entries = 256;
    int rc = io_uring_queue_init_params(128, &ring, &params);
    if (rc < 0)
      throw std::system_error(-rc, std::generic_category(), "io_uring_setup");
  }
  ~ckv_io() { io_uring_queue_exit(&ring); }

  int enqueue(bool write, uint64_t id, uint64_t region, uint64_t off,
              uint64_t pos, uint64_t len, uint64_t* out) {
    if (fatal) return fatal;
    if (free.empty()) return -EAGAIN;
    if (sequence == CKV_MLA_WAITER - 1) return -EOVERFLOW;
    auto writer = cfg.pages() ? id >> 32 : cfg.ranks;
    if (cfg.pages() && (!ckv::Profile::page_tp(writer) || (write && writer != cfg.ranks)))
      return -EINVAL;
    const bool pooled = !write && cfg.mla_slots && region >= (1ull << 16);
    const bool split = !pooled && !write && cfg.shared_read(id);
    id = cfg.physical(id);
    if (!id || id > cfg.extent_count() || !out || !len ||
        pos >= cfg.block_bytes || pos % chunk || len > cfg.block_bytes - pos ||
        (len % chunk && pos + len != cfg.block_bytes) || off % 4096)
      return -EINVAL;
    const bool shared = region == CKV_WRITE_REGION;
    if (shared && (!write || pos || len != cfg.block_bytes || off % stride ||
                   off / stride % cfg.shards() != rank))
      return -EINVAL;
    if (pooled) {
      if (ckv::Profile::mla_slot(region) >= cfg.mla_slots ||
          off != ckv::Profile::mla_slot(region) * stride + pos ||
          len != std::min(chunk, stride - pos)) return -EINVAL;
    } else if (!shared && region != (split ? 3u : 1u)) return -EINVAL;
    auto& mem = pooled ? mla : split ? splits[id - 1] : (shared ? stage : local);
    if (!mem.base || off > mem.size || len > mem.size - off ||
        off % stride != pos || (split && off != pos))
      return -EINVAL;
    if (write && cfg.single_mla() && rank != 0) return -EPERM;
    auto where = ckv::file::locate(id, cfg.disk_bytes());
    uint64_t logical = len;
    uint32_t* fence = nullptr;
    if (split) {
      // MLA consumers all use the same bytes. Qwen consumers instead
      // select different heads from one wider source shard.
      if (cfg.pages()) {
        const uint64_t ratio = cfg.ranks / writer;
        pos = off = (rank / ratio * stride + pos) * ratio;
        len *= ratio;
      }
      fence = reinterpret_cast<uint32_t*>(mem.base + cfg.disk_bytes()) + pos / 4096;
    } else if (cfg.global_heads() || cfg.pages()) {
      where.offset += rank * stride;
    }
    auto* q = free.back();
    free.pop_back();
    *q = {++sequence, where.offset + pos, len,   0, pool.files[where.file],
          0,          mem.base + off,     write, 0, Clock::now()};
    q->logical = logical;
    // MLA assigns each chunk before either rank enqueues it. Keep the
    // same owner for temporary windows and preallocated slots.
    const bool peer = cfg.single_mla() && ((id + pos / chunk) % 2 != rank);
    if (pooled) {
      auto* flags = reinterpret_cast<ckv::ReadFence*>(mla.base + cfg.mla_bytes());
      q->pooled = flags + off / 4096;
      q->flight = region;
      // Alternate chunks within the block. Flip the owner on adjacent
      // extents so that the shorter final chunk is shared across ranks.
      q->follower = peer || !q->pooled->claim(region);
      if (q->follower) q->id |= CKV_MLA_WAITER;
      if (q->follower) q->issued = len;
    } else if (fence) {
      q->fence = fence;
      uint32_t empty = 0;
      q->follower = peer || !__atomic_compare_exchange_n(fence, &empty, 1, false,
                                               __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
      if (cfg.single_mla() && q->follower) q->id |= CKV_MLA_WAITER;
      if (q->follower) q->issued = len;
    }
    q->full = {q, chunk};
    q->tail = {q, len % chunk};
    active.push_back(q);
    *out = q->id;
    return 0;
  }

  void issue(Request& q, unsigned limit) {
    while (q.ready() && stats.outstanding < cfg.read_qd &&
           (!q.write || writing < limit)) {
      auto* sqe = io_uring_get_sqe(&ring);
      if (!sqe) break;
      auto* ptr = q.data + q.issued;
      auto& tag = q.size - q.issued < chunk ? q.tail : q.full;
      if (q.write) {
        io_uring_prep_write(sqe, q.fd, ptr, tag.length, q.offset + q.issued);
        ++writing;
      } else {
        io_uring_prep_read(sqe, q.fd, ptr, tag.length, q.offset + q.issued);
        bytes.fetch_add(tag.length, std::memory_order_relaxed);
      }
      io_uring_sqe_set_data(sqe, &tag);
      q.issued += tag.length;
      ++q.pending;
      ++stats.outstanding;
      stats.peak = std::max(stats.peak, stats.outstanding);
      ++(q.write ? stats.writes : stats.reads);
    }
  }

  void schedule(WritePressure pressure) {
    // Credits count physical SQEs, not parent blocks or SQ ring capacity.
    if (stats.outstanding == cfg.read_qd) return;
    const bool prioritize =
        cfg.priority &&
        std::any_of(active.begin(), active.end(),
                    [](const Request* q) { return !q->write && q->busy(); });
    if (!prioritize) {
      for (auto* q : active) issue(*q, cfg.read_qd);
      return;
    }
    // Give delayed writes a bounded head start before reads refill the ring.
    const unsigned limit = pressure == WritePressure::Drain       ? cfg.read_qd
                           : pressure == WritePressure::HighWater ? 4
                           : pressure == WritePressure::Aged      ? 1
                                                                  : 0;
    if (writing < limit) {
      for (auto* q : active)
        if (q->write && q->ready()) {
          issue(*q, limit);
          break;
        }
    }
    for (auto* q : active)
      if (!q->write) issue(*q, 0);
    if (writing < limit)
      for (auto* q : active)
        if (q->write) issue(*q, limit);
  }

  int poll(ckv_result* results, unsigned max, WritePressure pressure) {
    if (fatal) return fatal;
    if (!results || !max) return -EINVAL;
    unsigned head, count = 0;
    io_uring_cqe* cqe;
    io_uring_for_each_cqe(&ring, head, cqe) {
      auto* tag = static_cast<Completion*>(io_uring_cqe_get_data(cqe));
      auto* q = tag->parent;
      if (cqe->res != int(tag->length) && !q->error)
        q->error = cqe->res < 0 ? cqe->res : -EIO;
      --q->pending;
      --stats.outstanding;
      ++stats.completed;
      if (q->write) --writing;
      ++count;
    }
    io_uring_cq_advance(&ring, count);
    unsigned out = 0;
    // A failed parent also retains the buffer until every issued CQE arrives.
    auto end = std::remove_if(active.begin(), active.end(), [&](Request* q) {
      if (out == max || q->pending || q->ready()) return false;
      if (q->pooled) {
        if (q->follower) {
          int rc = q->pooled->result(q->flight);
          if (rc == -ESTALE) {
            // The designated peer may not have reached this chunk. Never
            // wait indefinitely for an unclaimed transfer if ranks submit
            // requests in a different order. CAS prevents duplicate I/O.
            if (Clock::now() - q->queued < std::chrono::milliseconds(100))
              return false;
            if (q->pooled->claim(q->flight)) {
              q->follower = false;
              q->issued = 0;
              return false;
            }
            rc = q->pooled->result(q->flight);
          }
          if (rc == -EAGAIN && Clock::now() - q->queued < std::chrono::seconds(30))
            return false;
          q->error = rc == -EAGAIN ? -ETIMEDOUT : rc;
        } else {
          q->pooled->finish(q->flight, q->error);
        }
      } else if (q->follower) {
        auto state = __atomic_load_n(q->fence, __ATOMIC_ACQUIRE);
        if (!state && cfg.single_mla()) {
          // Same bounded takeover as a pooled read. A late owner joins
          // the outstanding read instead of issuing a second one.
          if (Clock::now() - q->queued < std::chrono::milliseconds(100))
            return false;
          if (__atomic_compare_exchange_n(q->fence, &state, 1, false,
                                          __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            q->follower = false;
            q->issued = 0;
            return false;
          }
        }
        if (state == 1) return false;
        if (state != 2) q->error = -EIO;
      } else if (q->fence) {
        __atomic_store_n(q->fence, q->error ? 3u : 2u, __ATOMIC_RELEASE);
      }
      results[out++] = {q->id, q->error, q->error ? 0 : q->logical, q->follower};
      free.push_back(q);
      return true;
    });
    active.erase(end, active.end());
    schedule(pressure);
    if (io_uring_sq_ready(&ring)) {
      int rc = io_uring_submit(&ring);
      if (rc < 0 && rc != -EINTR && rc != -EAGAIN && rc != -EBUSY)
        return fatal = rc;
    }
    return int(out);
  }
};

extern "C" int ckv_open(const char* path, uint32_t rank, uint32_t ranks,
                        const char* name, ckv_io_t** out) try {
  if (!path || !name || !out) return -EINVAL;
  auto cfg = ckv::Profile::load(path);
  if (cfg.ranks != ranks || rank >= ranks) return -EINVAL;
  *out = new ckv_io(std::move(cfg), rank, name);
  return 0;
} catch (const std::system_error& e) {
  std::fprintf(stderr, "io_uring: %s\n", e.what());
  return -e.code().value();
} catch (const std::exception& e) {
  std::fprintf(stderr, "io_uring: %s\n", e.what());
  return -EINVAL;
}

extern "C" int ckv_get_layout(ckv_io_t* c, ckv_layout* out) {
  if (!c || !out) return -EINVAL;
  *out = {c->cfg.block_bytes,
          4096,
          c->cfg.block_bytes * c->cfg.capacity,
          false,
          c->cfg.cores[c->rank],
          c->mla.base,
          c->cfg.mla_bytes(),
          c->chunk,
          c->stage.base,
          c->stage.size,
          c->cfg.read_qd,
          c->stride,
          c->cfg.kbudget_bytes,
          c->cfg.mla_restore_high_priority,
          c->cfg.mla_batch_dma,
          c->cfg.global_heads(), c->cfg.single_mla(), c->cfg.pages(),
          c->cfg.private_for(c->rank), c->cfg.primary_only()};
  return 0;
}
extern "C" int ckv_split_map(ckv_io_t* c, uint64_t ref, void** addr) {
  const auto id = c->cfg.physical(ref);
  if (!id || id > c->splits.size() || !c->cfg.shared_read(ref) || !addr) return -EINVAL;
  auto& m = c->splits[id - 1];
  if (m.base) return -EBUSY;
  auto off = ckv::file::split_offset(c->cfg, id - 1);
  const auto length = ckv::file::split_span(c->cfg);
  int rc;
  do { rc = posix_fallocate(c->pool.stage, off, length); } while (rc == EINTR);
  if (rc) return -rc;
  auto ptr = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_SHARED,
                  c->pool.stage, off);
  if (ptr == MAP_FAILED) return -errno;
  *addr = m.base = static_cast<char*>(ptr);
  m.size = length;
  return 0;
}
extern "C" int ckv_split_unmap(ckv_io_t* c, uint64_t ref) {
  const auto id = c->cfg.physical(ref);
  if (!id || id > c->splits.size()) return -EINVAL;
  return c->splits[id - 1].release();
}
extern "C" int ckv_alloc(ckv_io_t* c, uint64_t n, void** base,
                         uint64_t* ref) try {
  if (!base || !ref || !n || c->local.base) return -EINVAL;
  c->local.map(n);
  *base = c->local.base;
  *ref = 1;
  return 0;
} catch (const std::system_error& e) {
  return -e.code().value();
} catch (...) {
  return -ENOMEM;
}
extern "C" int ckv_free(ckv_io_t* c, uint64_t ref) {
  if (!c->active.empty()) return -EBUSY;
  if (ref != 1 || !c->local.base) return -EINVAL;
  return c->local.release();
}
extern "C" int ckv_read(ckv_io_t* c, uintptr_t b, uint64_t r, uint64_t off,
                        uint64_t pos, uint64_t n, uint64_t* id) {
  return c->enqueue(false, b, r, off, pos, n, id);
}
extern "C" int ckv_write(ckv_io_t* c, uintptr_t b, uint64_t r, uint64_t off,
                         uint64_t pos, uint64_t n, uint64_t* id) {
  return c->enqueue(true, b, r, off, pos, n, id);
}
extern "C" int ckv_poll(ckv_io_t* c, ckv_result* out, uint32_t n,
                        WritePressure pressure) {
  return c->poll(out, n, pressure);
}
extern "C" uint64_t ckv_read_bytes(ckv_io_t* c) {
  return c->bytes.load();
}
ckv_uring_stats ckv_uring_counters(ckv_io_t* c) {
  return c->stats;
}
extern "C" int ckv_maintain(ckv_io_t* c) {
  return c->fatal;
}
extern "C" void ckv_close(ckv_io_t* c) {
  delete c;
}
