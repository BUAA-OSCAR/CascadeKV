// SPDX-License-Identifier: Apache-2.0
#include "file_blob.h"
#include "ckv/shard.h"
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
constexpr auto shared_read_timeout = std::chrono::seconds(30);
struct Request;
struct Completion {
  Request* parent;
  uint64_t length;
#ifdef CKV_URING_LEGACY
  iovec vec{};
#endif
};
struct Request {
  uint64_t id, offset, size, issued = 0;
  uint64_t file;
  int error = 0;
  char* data;
  bool write;
  unsigned pending = 0;
  Clock::time_point queued;
  // CQEs may arrive out of order. All full SQEs share an immutable tag;
  // a short final SQE carries its own expected length until the parent drains.
  Completion full{}, tail{};
  ckv::ReadFence* fence = nullptr;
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
  // Only the queue owner touches these. The last CQE closes the blob.
  struct ActiveBlob {
    ckv::file::Fd fd;
    unsigned pending = 0;
  };
  std::vector<ActiveBlob> blobs;
  const uint64_t chunk, stride;
  const uint32_t rank;
  Mapping stage, local, windows;
  std::vector<Mapping> splits;
  io_uring ring{};
#ifdef CKV_URING_LEGACY
  // A vector belongs to an in-flight SQE, not to a parent request or SQ slot.
  std::vector<Completion> vectors;
  std::vector<Completion*> available;
#endif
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
        blobs(pool.blobs.size()),
        chunk(cfg.chunk_bytes()),
        stride(cfg.block_bytes),
        rank(r) {
    stage.map(cfg.write_bytes(), pool.stage);
    if (cfg.staging.read_windows)
      windows.map(ckv::file::pool_span(cfg), pool.stage,
                  cfg.write_bytes() + cfg.staging_limits.header);
    if (cfg.staging.mode == ckv::ReadMode::Mapped) splits.resize(cfg.capacity);
    active.reserve(records.size());
    for (auto& q : records) free.push_back(&q);
    io_uring_params params{};
#ifdef CKV_URING_LEGACY
    vectors.resize(cfg.read_qd);
    for (auto& completion : vectors) available.push_back(&completion);
#else
    params.flags = IORING_SETUP_CQSIZE;
    params.cq_entries = 256;
#endif
    int rc = io_uring_queue_init_params(128, &ring, &params);
    if (rc < 0)
      throw std::system_error(-rc, std::generic_category(), "io_uring_setup");
  }
  ~ckv_io() { io_uring_queue_exit(&ring); }

  int enqueue(bool write, uint64_t id, uint64_t region, uint64_t off,
              uint64_t pos, uint64_t len, uint64_t* out) {
    if (fatal) return fatal;
    if (free.empty()) return -EAGAIN;
    if (sequence == CKV_SHARED_WAITER - 1) return -EOVERFLOW;
    if (auto rc = ckv::check_shard_access(cfg, rank, id, write)) return rc;
    const auto range = ckv::shard_range(cfg, rank, id, pos, len);
    const bool shared = !write && cfg.shared_read(id);
    const bool mapped = shared && cfg.staging.mode == ckv::ReadMode::Mapped;
    id = cfg.physical(id);
    if (!id || id > cfg.extent_count() || !out || !len || pos >= stride ||
        pos % chunk || len > stride - pos ||
        (len % chunk && pos + len != stride) || off % 4096)
      return -EINVAL;

    auto* mem = &local;
    ckv::ReadFence* fence = nullptr;
    if (shared) {
      if (len != std::min(chunk, stride - pos)) return -EINVAL;
      // Sparse mappings are cleared on release. Pooled windows use the
      // generation in the lease to separate successive uses of a slot.
      if (mapped) {
        if (region != CKV_SPLIT_REGION || off != pos) return -EINVAL;
        mem = &splits[id - 1];
        off = range.offset;
        region = 1;
      } else {
        const auto slot = ckv::pool_slot(region);
        const auto base = slot * cfg.disk_bytes();
        if (region < (1ull << 16) || slot >= cfg.staging.read_windows ||
            off != base + range.source + pos)
          return -EINVAL;
        mem = &windows;
        off = base + range.offset;
      }
      if (!mem->base) return -EINVAL;
      const auto data = mapped ? cfg.disk_bytes() : cfg.window_bytes();
      fence = reinterpret_cast<ckv::ReadFence*>(mem->base + data) +
              ckv::ReadFence::index(off);
    } else if (region == CKV_WRITE_REGION) {
      if (!write || !ckv::valid_staged_write(cfg, rank, off, pos, len))
        return -EINVAL;
      mem = &stage;
    } else if (region != 1 || off % stride != pos) {
      return -EINVAL;
    }
    if (!mem->base || off > mem->size || range.length > mem->size - off)
      return -EINVAL;
    auto where = ckv::file::locate(id, cfg.disk_bytes());
    auto* q = free.back();
    free.pop_back();
    *q = {++sequence,
          where.offset + range.offset,
          range.length,
          0,
          where.file,
          0,
          mem->base + off,
          write,
          0,
          Clock::now()};
    q->logical = len;
    if (fence) {
      q->fence = fence;
      q->flight = region;
      q->follower = !fence->claim(region);
    }
    if (q->follower) {
      q->id |= CKV_SHARED_WAITER;
      q->issued = range.length;
    }
    q->full = {q, chunk};
    q->tail = {q, range.length % chunk};
    active.push_back(q);
    *out = q->id;
    return 0;
  }

  void issue(Request& q, unsigned limit) {
    while (q.ready() && stats.outstanding < cfg.read_qd &&
           (!q.write || writing < limit)) {
      auto& blob = blobs[q.file];
      if (!q.pending) {
        try {
          pool.ensure_blob(q.file, blob.fd);
        } catch (const std::system_error& e) {
          int code = e.code().value();
          if ((code == EMFILE || code == ENFILE) && stats.outstanding) break;
          q.error = -code;
          break;
        } catch (const std::exception&) {
          q.error = -EIO;
          break;
        }
      }
      auto* sqe = io_uring_get_sqe(&ring);
      if (!sqe) {
        if (!blob.pending) blob.fd = {};
        break;
      }
      auto* ptr = q.data + q.issued;
      auto& tag = q.size - q.issued < chunk ? q.tail : q.full;
#ifdef CKV_URING_LEGACY
      auto* completion = available.back();
      available.pop_back();
      *completion = {&q, tag.length, {ptr, tag.length}};
      if (q.write)
        io_uring_prep_writev(sqe, blob.fd, &completion->vec, 1,
                             q.offset + q.issued);
      else
        io_uring_prep_readv(sqe, blob.fd, &completion->vec, 1,
                            q.offset + q.issued);
      io_uring_sqe_set_data(sqe, completion);
#else
      if (q.write) {
        io_uring_prep_write(sqe, blob.fd, ptr, tag.length, q.offset + q.issued);
      } else {
        io_uring_prep_read(sqe, blob.fd, ptr, tag.length, q.offset + q.issued);
      }
      io_uring_sqe_set_data(sqe, &tag);
#endif
      if (q.write)
        ++writing;
      else
        bytes.fetch_add(tag.length, std::memory_order_relaxed);
      q.issued += tag.length;
      ++q.pending;
      ++blob.pending;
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
#ifdef CKV_URING_LEGACY
      available.push_back(tag);
#endif
      --q->pending;
      auto& blob = blobs[q->file];
      if (!--blob.pending) blob.fd = {};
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
      if (q->fence) {
        if (q->follower) {
          int rc = q->fence->result(q->flight);
          if (rc == -EAGAIN && Clock::now() - q->queued < shared_read_timeout)
            return false;
          q->error = rc == -EAGAIN ? -ETIMEDOUT : rc;
        } else {
          q->fence->finish(q->flight, q->error);
        }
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

static int map_split(ckv_io_t* c, uint64_t ref, void** addr) {
  const auto id = c->cfg.physical(ref);
  if (!id || id > c->splits.size() || !c->cfg.shared_read(ref) || !addr) return -EINVAL;
  auto& m = c->splits[id - 1];
  if (m.base) return -EBUSY;
  auto off = ckv::file::split_offset(c->cfg, id - 1);
  const auto length = ckv::split_span(c->cfg);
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
static int unmap_split(ckv_io_t* c, uint64_t ref) {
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

extern "C" int ckv_get_layout(ckv_io_t* c, ckv_layout* out) {
  if (!c || !out) return -EINVAL;
  *out = {c->cfg.block_bytes,
          4096,
          c->cfg.block_bytes * c->cfg.capacity,
          c->cfg.cores[c->rank],
          c->windows.base,
          c->cfg.window_bytes(),
          c->chunk,
          c->stage.base,
          c->stage.size,
          c->cfg.read_qd};
  out->split = {map_split, unmap_split};
  return 0;
}
