// SPDX-License-Identifier: Apache-2.0
#include "file_blob.h"
#include "ckv/io.h"
#include <liburing.h>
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
  bool ready() const { return !error && issued < size; }
};
struct Mapping {
  char* base = nullptr;
  uint64_t size = 0;
  void map(uint64_t length, int fd = -1) {
    void* p =
        mmap(nullptr, length, PROT_READ | PROT_WRITE,
             (fd < 0 ? MAP_PRIVATE | MAP_ANONYMOUS : MAP_SHARED) | MAP_POPULATE,
             fd, 0);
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
  Mapping stage, local;
  io_uring ring{};
  std::atomic<uint64_t> bytes{0};
  uint64_t sequence = 0;
  std::array<Request, CKV_MAX_INFLIGHT> records{};
  std::vector<Request*> free, active;
  ckv_uring_stats stats;

  unsigned writing = 0;
  bool high_water = false, draining = false;
  int fatal = 0;

  ckv_io(ckv::Profile p, uint32_t r, const char* name)
      : cfg(std::move(p)),
        pool(cfg, name, false),
        chunk(cfg.chunk_bytes()),
        stride(cfg.slot_bytes()),
        rank(r) {
    stage.map(ckv::file::stage_bytes(cfg), pool.stage);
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
    if (!id || id > cfg.extent_count() || !out || !len ||
        pos >= cfg.block_bytes || pos % chunk || len > cfg.block_bytes - pos ||
        (len % chunk && pos + len != cfg.block_bytes) || off % 4096)
      return -EINVAL;
    const bool shared = region == CKV_WRITE_REGION;
    if (shared && (!write || pos || len != cfg.block_bytes || off % stride ||
                   off / stride % cfg.ranks != rank))
      return -EINVAL;
    if (!shared && region != 1) return -EINVAL;
    auto& mem = shared ? stage : local;
    if (!mem.base || off > mem.size || len > mem.size - off ||
        off % stride != pos)
      return -EINVAL;
    if (write && cfg.single_mla() && rank != 0) return -EPERM;
    auto where = ckv::file::locate(id, cfg.disk_bytes());
    if (cfg.global_heads()) where.offset += rank * stride;
    auto* q = free.back();
    free.pop_back();
    *q = {++sequence, where.offset + pos, len,   0, pool.files[where.file],
          0,          mem.base + off,     write, 0, Clock::now()};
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

  int dispatch() {
    // Credits count physical SQEs, not parent blocks or SQ ring capacity.
    bool reads = false;
    Request* first_write = nullptr;
    for (auto* q : active) {
      if (!q->write && !q->error) reads = true;
      if (q->write && q->ready() && !first_write) first_write = q;
    }
    if (!cfg.priority) {
      for (auto* q : active) issue(*q, cfg.read_qd);
    }
    unsigned limit = cfg.read_qd;
    if (cfg.priority && reads && !draining && first_write) {
      const bool old =
          Clock::now() - first_write->queued >= std::chrono::milliseconds(100);
      limit = high_water ? 4 : old ? 1 : 0;
      // Reserve a bounded number of credits before reads refill the ring.
      if (limit) issue(*first_write, limit);
    }
    if (cfg.priority) {
      for (auto* q : active)
        if (!q->write) issue(*q, 0);
      for (auto* q : active)
        if (q->write) issue(*q, limit);
    }
    if (io_uring_sq_ready(&ring)) {
      int rc = io_uring_submit(&ring);
      if (rc < 0 && rc != -EINTR && rc != -EAGAIN && rc != -EBUSY)
        return fatal = rc;
    }
    return 0;
  }

  int poll(ckv_result* results, unsigned max) {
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
      results[out++] = {q->id, q->error, q->error ? 0 : q->size};
      free.push_back(q);
      return true;
    });
    active.erase(end, active.end());
    if (dispatch() < 0) return fatal;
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
          nullptr,
          0,
          c->chunk,
          c->stage.base,
          c->stage.size,
          c->cfg.read_qd,
          c->stride,
          c->cfg.kbudget_bytes,
          c->cfg.mla_restore_high_priority,
          c->cfg.global_heads(), c->cfg.single_mla()};
  return 0;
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
extern "C" int ckv_poll(ckv_io_t* c, ckv_result* out, uint32_t n) {
  return c->poll(out, n);
}
extern "C" void ckv_write_pressure(ckv_io_t* c, bool high, bool drain) {
  c->high_water = high;
  c->draining = drain;
}
extern "C" uint64_t ckv_read_bytes(ckv_io_t* c) {
  return c->bytes.load();
}
extern "C" ckv_uring_stats ckv_uring_counters(ckv_io_t* c) {
  return c->stats;
}
extern "C" int ckv_maintain(ckv_io_t* c) {
  return c->fatal;
}
extern "C" void ckv_close(ckv_io_t* c) {
  delete c;
}
