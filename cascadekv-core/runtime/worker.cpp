// SPDX-License-Identifier: Apache-2.0
#include "worker.h"
#include "ckv/profile.h"
#include "ckv/flight.h"

#include "backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace cascadekv {
namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
void check(int rc, const char* action) {
  if (rc)
    throw std::runtime_error(std::string(action) +
                             " failed: " + std::to_string(rc));
}
constexpr uint64_t MiB = 1ull << 20;
// Only private buffers consume lane slots. Staged hits and replicated
// reads instead borrow a host window pinned by the directory.
size_t private_slots(const Op* ops, size_t n) {
  return std::count_if(ops, ops + n,
                       [](const Op& op) { return !op.stage && !op.flight; });
}
struct Read {
  size_t slots;
  uint64_t ticket;
  std::string rid;
  std::vector<Op> ops;
};
long long stamp(Clock::time_point t) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             t.time_since_epoch())
      .count();
}
struct Write {
  Op op;
  int stage;
  Clock::time_point staged{}, submitted{};
};
}  // namespace

struct Worker::State {
  Geometry g;
  device::Layout layout;
  ckv_io_t* client = nullptr;
  Queue* queue = nullptr;
  Lane* lane = nullptr;
  void* base = nullptr;
  uint64_t ref = 0, bytes = 0, unit = 0;
  bool pinned = false, mla = false;
  int parts = 1;
  uint64_t chunk = 0, slot_bytes = 0;
  std::vector<Region> slots;
  std::unique_ptr<ckv::Metadata> shared;
  bool replicated = false, shared_mla = false;
  bool page_layout = false;
#ifdef CKV_URING
  struct SplitPin { void* addr; size_t users; };
  std::unordered_map<uint64_t, SplitPin> split_pins;
  // The metadata lease owns the shared pages. This process only owns its
  // CUDA registration. Concurrent restores of a prefix share that pin.
  Region borrow_split(uint64_t ref) {
    auto it = split_pins.find(ref);
    if (it == split_pins.end()) {
      void* addr = nullptr;
      check(device::select(g.device), "select read device");
      check(ckv_split_map(client, ref, &addr), "map shared read");
      auto status = device::pin(addr, page_layout ? bytes * g.ranks : bytes);
      if (status) {
        ckv_split_unmap(client, ref);
        check(status, "pin shared read");
      }
      it = split_pins.emplace(ref, SplitPin{addr, 0}).first;
    }
    ++it->second.users;
    if (shared_mla) return {uintptr_t(it->second.addr), 3, 0};
    auto ratio = g.ranks / (ref >> 32);
    return {uintptr_t(it->second.addr) + (g.rank / ratio) * ratio * bytes, 3, 0};
  }
  void return_split(uint64_t ref) {
    auto& pin = split_pins.at(ref);
    if (!--pin.users) {
      check(device::select(g.device), "select read device");
      check(device::unpin(pin.addr), "unpin shared read");
      check(ckv_split_unmap(client, ref), "unmap shared read");
      split_pins.erase(ref);
    }
  }
#endif
  void* shared_base = nullptr;
  uint64_t shared_bytes = 0;
  void* write_base = nullptr;
  uint64_t write_bytes = 0;
  uint64_t storage_id(const Op& op) const {
    return shared->extent(op.slot, op.version);
  }
  Region window(const Op& op) const {
    auto shard = replicated ? op.stage - 1 : (op.stage - 1) * g.ranks + g.rank;
    if (op.flight || shard >= write_bytes / slot_bytes)
      throw std::runtime_error("invalid shared staging window");
    auto offset = shard * slot_bytes;
    return {uintptr_t(write_base) + offset, CKV_WRITE_REGION, offset};
  }
  device::Stream streams[2]{};
  void* scratch[2]{};
  std::unique_ptr<CpuBarrier> barrier;
  std::mutex mutex;
  std::condition_variable space;
  std::thread owner;
  bool stopping = false, force = false, fence = false;
  // Outstanding operations gate flush/serialization; capacity is separate.
  size_t writing = 0, reading = 0, occupied = 0;
  bool copying = false, needs_fence = false;
  std::vector<std::thread> readers;
  std::deque<Read> ready_reads;
  std::vector<std::string> completed;
  uint64_t issued = 0, retired = 0;
  bool closing = false, aggregate = true;
  int concurrency = 0;
  Clock::time_point first, last;
  std::deque<Write> buffered;
  struct Copy {
    device::Event done;
    Clock::time_point started;
    std::vector<Write> batch;
    device::Event guard = nullptr;  // borrowed from the snapshot ring
  };
  std::deque<Copy> pending_copies;
  std::vector<uint64_t> destinations;
  uint64_t restore_epoch = 0;

  // Called by the producer under mutex, before publishing a restore group.
  // A completed D2H has already released all pages in its source snapshot.
  void protect_sources(const std::vector<Op>& ops) {
    if (destinations.empty() || pending_copies.empty()) return;
    ++restore_epoch;
    for (const auto& op : ops)
      for (int i = op.skip / g.page; i < kBlock / g.page; ++i)
        destinations.at(op.pages[i]) = restore_epoch;
    for (auto& copy : pending_copies) {
      if (!copy.guard) continue;
      auto conflict = [&](const Write& w) {
        auto first = w.op.pages.begin();
        return std::any_of(first, first + kBlock / g.page, [&](uint32_t page) {
          return destinations[page] == restore_epoch;
        });
      };
      if (std::any_of(copy.batch.begin(), copy.batch.end(), conflict)) {
        // A reused ring event can only strengthen the dependency: its
        // producer waits for the previous outbound copy before re-recording.
        for (auto stream : streams)
          check(device::wait_on(stream, copy.guard), "protect snapshot source");
        copy.guard = nullptr;  // both streams order all later copies
      }
    }
  }
  struct Snapshot {
    void* gpu = nullptr;
    device::Event ready = nullptr, free = nullptr;
  };
  std::vector<Snapshot> ring;
  size_t next = 0;
  device::Stream outbound = nullptr;
  std::exception_ptr error;
  std::unique_ptr<std::FILE, decltype(&std::fclose)> trace{nullptr,
                                                           std::fclose};

  decltype(trace) bandwidth{nullptr, std::fclose};

  // One file per rank. R/W are NVMe operations. S and B mark staging and
  // batch release. G records GPU queue, submission and fence observation.
  // Use monotonic timestamps so both ranks share a timeline.
  void record(char kind, uint64_t size, long long queued, long long start,
              long long end) {
    if (std::fprintf(trace.get(), "%c,%llu,%lld,%lld,%lld\n", kind,
                     static_cast<unsigned long long>(size), queued, start,
                     end) < 0)
      throw std::runtime_error("cannot write I/O trace");
  }

  void init(const Geometry& shape) {
    g = shape;
    if (g.page < 16 || kBlock % g.page || g.layers < 1 || g.width < 1 ||
        g.blocks < 1 || g.rank < 0 || g.rank >= g.ranks || g.capacity < 1)
      throw std::invalid_argument("bad KV geometry");
    layout.init(g);
    mla = layout.mla;
    if (auto* dir = std::getenv("AE_BANDWIDTH_DIR"); dir && *dir) {
      auto path = std::string(dir) + "/rank-" + std::to_string(g.rank) + ".bin";
      bandwidth.reset(std::fopen(path.c_str(), "wbx"));
      if (!bandwidth) throw std::runtime_error("cannot create " + path);
      std::setvbuf(bandwidth.get(), nullptr, _IONBF, 0);
    }
    if (auto* prefix = std::getenv("CASCADEKV_IO_TRACE"); prefix && *prefix) {
      auto path = std::string(prefix) + "." + std::to_string(g.rank) + ".csv";
      trace.reset(std::fopen(path.c_str(), "wx"));
      if (!trace) throw std::runtime_error("cannot create " + path);
      std::setvbuf(trace.get(), nullptr, _IOLBF, 0);
      std::fputs("kind,bytes,queued_ns,start_ns,end_ns\n", trace.get());
    }
    check(device::select(g.device), "select device");
    shared = std::make_unique<ckv::Metadata>(
        g.metadata_socket, g.profile, g.directory, g.fingerprint, g.rank,
        g.ranks, g.capacity, g.stage == Stage::Full);
    auto& pool = shared->pool();
    check(ckv_open(g.profile.c_str(), g.rank, g.ranks, pool.c_str(), &client),
          "open NVMe");
    ckv_layout m{};
    check(ckv_get_layout(client, &m), "NVMe metadata");
    replicated = m.replicated;
    if (replicated && !mla)
      throw std::invalid_argument(
          "replicated storage requires verified MLA with shared metadata");

    bytes = layout.bytes;
    slot_bytes = bytes;
#ifdef CKV_URING
    slot_bytes = m.slot_bytes;
    const bool shared_only = m.mla_primary_only && g.rank != 0;
    if (m.private_staging || shared_only) {
      g.staging_bytes = shared->page_private() ? shared->page_private() : m.private_staging;
      std::fprintf(stderr, "CascadeKV rank %d private_staging_bytes=%lu shared_read_bytes=%lu%c",
                   g.rank, g.staging_bytes, m.shared_bytes, 10);
    }
    if (slot_bytes < bytes || (!shared_only && g.staging_bytes < slot_bytes))
      throw std::invalid_argument("staging cannot hold a KV block");
#else
    constexpr bool shared_only = false;
    if (m.private_staging) {
      g.staging_bytes = m.private_staging;
      std::fprintf(stderr, "CascadeKV rank %d private_staging_bytes=%lu shared_read_bytes=%lu shared_write_bytes=%lu\n",
                   g.rank, g.staging_bytes, m.shared_bytes, m.write_bytes);
    }
#endif
    if (m.single_mla || m.pages) {
#ifdef CKV_ASCEND
      throw std::invalid_argument("portable profiles require CUDA");
#else
      if (g.stage != Stage::Full || mla != m.single_mla ||
          (mla ? (g.layers != 27 || g.width != 1152) :
                 (g.layers != 48 || g.width * g.ranks != 2048)))
        throw std::invalid_argument("unsupported portable KV geometry or stage");
      page_layout = layout.pages = m.pages;
#ifdef CKV_URING
      shared_mla = m.single_mla && g.ranks > 1;
      replicated = m.mla_primary_only;
#endif
#endif
    }
    unit = m.io_unit_size;
    if (!unit || bytes % unit || bytes % 4096 || bytes != m.block_bytes ||
        m.capacity_bytes / bytes < uint64_t(g.capacity) ||
        (!shared_only && g.staging_bytes < bytes))
      throw std::runtime_error(
          "NVMe profile mismatch, expected bytes=" + std::to_string(bytes) +
          ", actual=" + std::to_string(m.block_bytes) +
          ", capacity=" + std::to_string(m.capacity_bytes));
    aggregate = g.stage == Stage::Scheduler || g.stage == Stage::Full;
    chunk = bytes;
    if (g.stage != Stage::Full)
      parts = 0;
    else {
      chunk = m.chunk_bytes;
      if (!chunk || chunk % unit || chunk > bytes)
        throw std::invalid_argument("invalid NVMe chunk size");
      parts = 1 + (bytes - 1) / chunk;
    }
    std::fprintf(stderr,
                 "CascadeKV rank %d block=%lu target=%lu chunk=%lu parts=%d "
                 "read_qd=%u\n",
                 g.rank, bytes, m.chunk_bytes, chunk, parts,
                 parts ? m.read_qd : 1u);
    // Scheduler and Full share the write path regardless of read chunking.
    bool needs_save = aggregate && g.width % 16 == 0 && (!mla || g.layers <= 64);
#ifdef CKV_URING
    if (shared_only) needs_save = false;
#endif
    if (needs_save) {
#ifndef CKV_ASCEND
      if (parts && g.async) destinations.resize(g.blocks);
#endif
      check(device::create_stream(&outbound), "D2H stream");
      // One 2048-token prefill step, bounded by the host staging pool.
      ring.resize(std::min<size_t>(8, g.staging_bytes / bytes));
      for (auto& slot : ring) {
        check(device::allocate(&slot.gpu, bytes), "save snapshot");
        check(device::create_event(&slot.ready), "snapshot ready");
        check(device::create_event(&slot.free), "snapshot free");
      }
    }
    std::fprintf(stderr,
                 "CascadeKV rank %d async_restore=%d snapshot_slots=%zu\n",
                 g.rank, int(g.async), ring.size());
    if (!shared_only) {
      check(ckv_alloc(client, g.staging_bytes, &base, &ref), "allocate staging");
      check(device::pin(base, g.staging_bytes), "pin staging");
      pinned = true;
    }
    if (m.write_bytes) {
      check(device::pin(m.write_base, m.write_bytes),
            "pin shared write staging");
      write_base = m.write_base;
      write_bytes = m.write_bytes;
    }
    if (m.shared_bytes) {
      check(device::pin(m.shared_base, m.shared_bytes),
            "pin shared MLA staging");
      shared_base = m.shared_base;
      shared_bytes = m.shared_bytes;
    }
    for (uint64_t off = 0; off + slot_bytes <= g.staging_bytes; off += slot_bytes)
      slots.push_back({uintptr_t(base) + off, ref, off});
    lane = parts ? cascadekv_lane_create(client, slots.data(), slots.size(),
                                         m.read_qd)
                 : cascadekv_lane_create_serial(client, slots.data(),
                                                slots.size());
    if (!lane) throw std::runtime_error("cannot allocate read lane");
    if (parts) {
      set_read_budget(lane, m.kbudget_bytes);
      std::fprintf(stderr, "CascadeKV rank %d kbudget_mib=%lu (0=unlimited)\n",
                   g.rank, m.kbudget_bytes >> 20);
    }
    uint64_t stream_ids[2];
    uint64_t scratch_ids[2]{};
    for (int i = 0; i < 2; ++i) {
#ifndef CKV_ASCEND
      // Keep the configured stream priority for both MLA restore paths.
      if (mla && m.mla_restore_high_priority) {
        int actual = 0;
        check(device::create_high_priority_stream(&streams[i], &actual),
              "create high-priority MLA restore stream");
        std::fprintf(stderr,
                     "CascadeKV rank %d MLA restore stream=%d priority=%d\n",
                     g.rank, i, actual);
      } else
#endif
      {
        check(device::create_stream(&streams[i]), "create transfer stream");
      }
#ifndef CKV_ASCEND
      if (mla && i == 0) {
        if (m.mla_batch_dma && g.layers <= 64 && g.width <= 65536 && g.width % 16 == 0)
          check(layout.probe_mla_dma(base ? base : shared_base, streams[i]),
                "probe MLA batch DMA");
        std::fprintf(stderr,
                     "CascadeKV rank %d MLA restore=%s scratch_bytes=%lu%s\n",
                     g.rank, layout.scratch ? "scatter" : "batch_dma",
                     layout.scratch ? 2 * bytes : 0,
                     m.mla_batch_dma && layout.scratch
                         ? " reason=batch_dma_unsupported" : "");
      }
#endif
      stream_ids[i] = uintptr_t(streams[i]);
      if (layout.scratch) {
        check(device::allocate(&scratch[i], bytes), "allocate scatter scratch");
        scratch_ids[i] = uintptr_t(scratch[i]);
      }
    }
    queue = layout.open(g, stream_ids, scratch_ids);
    if (!queue) throw std::runtime_error("cannot create DMA queue");
    owner = std::thread([this, core = m.core] { io_loop(core); });
    if (!parts || g.async) {
      concurrency = g.stage == Stage::Base ? 1 : kReaders;
      for (int i = 0; i < concurrency; ++i)
        readers.emplace_back([this, i] { read_loop(i); });
    }
  }
  ~State() {
    {
      std::lock_guard lock(mutex);
      closing = true;
    }
    space.notify_all();
    for (auto& t : readers) t.join();
    if (owner.joinable()) {
      {
        std::lock_guard lock(mutex);
        stopping = true;
      }
      cascadekv_lane_kick(lane);
      owner.join();
    }
    for (auto& copy : pending_copies) {
      device::wait(copy.done);
      device::destroy_event(copy.done);
    }
    if (outbound) device::drain(outbound);
    for (auto& slot : ring) {
      if (slot.ready) device::destroy_event(slot.ready);
      if (slot.free) device::destroy_event(slot.free);
      if (slot.gpu) device::release(slot.gpu);
    }
    if (outbound) device::destroy_stream(outbound);
    if (queue) cascadekv_queue_destroy(queue);
    if (lane) cascadekv_lane_destroy(lane);
    for (auto p : scratch)
      if (p) device::release(p);
    for (auto stream : streams)
      if (stream) device::destroy_stream(stream);
#ifdef CKV_URING
    for (auto& pin : split_pins) device::unpin(pin.second.addr);
#endif
    if (write_base) device::unpin(write_base);
    if (shared_base) device::unpin(shared_base);
    if (pinned) device::unpin(base);
    if (ref) ckv_free(client, ref);
    if (client) ckv_close(client);
  }
  void ensure_barrier() {
    // Worker initialization can precede creation of the scheduler.
    if (!parts && !barrier)
      barrier = std::make_unique<CpuBarrier>(g.directory, g.ranks, false);
  }
  void healthy() {
    if (error) std::rethrow_exception(error);
  }
  void wait_for(std::unique_lock<std::mutex>& lock, size_t needed) {
    if (occupied + needed <= slots.size()) return;
    force = true;
    cascadekv_lane_kick(lane);
    space.wait(lock,
               [&] { return error || occupied + needed <= slots.size(); });
    force = false;
    healthy();
  }
  void drain(std::unique_lock<std::mutex>& lock) {
    if (!writing && !reading && !copying) return healthy();
    force = true;
    cascadekv_lane_kick(lane);
    space.wait(lock,
               [&] { return error || (!writing && !reading && !copying); });
    force = false;
    healthy();
  }
  void publish(std::vector<Write>& group, Clock::time_point copy_start) {
    last = Clock::now();
    if (trace)
      record('S', group.size() * bytes, stamp(copy_start), stamp(copy_start),
             stamp(last));
    for (auto& w : group) {
      w.staged = last;
      if (w.op.stage && g.stage != Stage::Base)
        shared->publish(w.op.stage, w.op.version);
    }
    if (buffered.empty()) first = last;
    buffered.insert(buffered.end(), group.begin(), group.end());
  }
  void retire_copy(std::unique_lock<std::mutex>& lock) {
    while (!pending_copies.empty()) {
      auto event = pending_copies.front().done;
      lock.unlock();
      auto status = device::query(event);
      lock.lock();
      if (status == device::pending) return;
      check(status, "D2H completion");
      auto& copy = pending_copies.front();
      publish(copy.batch, copy.started);
      pending_copies.pop_front();
      check(device::destroy_event(event), "D2H event release");
      space.notify_all();
    }
  }
  void io_loop(int core) noexcept {
    try {
      if (core >= 0) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(core, &mask);
        if (sched_setaffinity(0, sizeof(mask), &mask))
          throw std::runtime_error("cannot pin NVMe worker");
      }
      if (aggregate) check(device::select(g.device), "writeback device");
      // Base issues one block at a time even when a step saves many blocks.
      const size_t write_depth = g.stage == Stage::Base ? 1 : 4;
      std::deque<Write> ready;
      std::unordered_map<uint64_t, Write> inflight;
      ckv_result out[CKV_IO_BURST];
      Clock::time_point deferred{}, admin{};
      auto oldest = Clock::time_point::max();
      for (;;) {
        if (Clock::now() >= admin) {
          check(ckv_maintain(client), "NVMe admin");
          admin = Clock::now() + 500ms;
        }
        bool pending, drain, high_water;
        Clock::time_point now;
        {
          std::unique_lock lock(mutex);
          retire_copy(lock);
          if (stopping && writing == 0) break;
          // The final GPU waiter can retire before this owner has sent the
          // last SSD completion. Order a requested flush on the owner itself.
          if (fence) {
            lock.unlock();
            shared->flush();
            lock.lock();
            fence = false;
            space.notify_all();
          }
          drain = force || closing;
          high_water = (!slots.empty() && occupied * 4 >= slots.size() * 3) ||
                       (!ready_reads.empty() &&
                        occupied + ready_reads.front().slots > slots.size());
          now = Clock::now();
          if (!buffered.empty() &&
              (!aggregate || drain || high_water ||
               buffered.size() * bytes >= 128 * MiB || now - last >= 20ms ||
               now - first >= 100ms)) {
            if (trace)
              record('B', bytes * buffered.size(), stamp(first), stamp(now),
                     stamp(now));
            ready.insert(ready.end(), buffered.begin(), buffered.end());
            buffered.clear();
          }
          pending = !buffered.empty() || !pending_copies.empty();
        }
        // One producer and one poller for the entire NVMe queue. The lane
        // consumes read completions and returns all other request ids here.
        const bool writing_ssd = !inflight.empty() || !ready.empty();
        const int idle = writing_ssd ? 0 : (pending ? 1 : 2);
        // A submitted block can still be waiting for physical queue credits.
        // Use its original staging time, including time spent in the batch.
        const auto deadline = now - 100ms;
        const bool aged = !ready.empty() && ready.front().staged <= deadline;
        const auto pressure = drain        ? WritePressure::Drain
                              : high_water ? WritePressure::HighWater
                              : aged || oldest <= deadline
                                  ? WritePressure::Aged
                                  : WritePressure::Normal;
        int n = cascadekv_lane_drive(lane, out, idle, pressure);
        if (n < 0) check(n, "poll NVMe");
        shared->read_done(completed_reads(lane));
        for (int i = 0; i < n; ++i) {
          auto& result = out[i];
          auto it = inflight.find(result.request_id);
          if (it == inflight.end())
            throw std::runtime_error("unknown NVMe completion");
          auto w = it->second;
          inflight.erase(it);
          if (w.staged == oldest) {
            oldest = Clock::time_point::max();
            for (const auto& entry : inflight)
              oldest = std::min(oldest, entry.second.staged);
          }
          check(result.status, "write");
          if (result.completed_bytes != bytes)
            throw std::runtime_error("short NVMe write");
          if (trace)
            record('W', bytes, stamp(w.staged), stamp(w.submitted),
                   stamp(Clock::now()));
          // Only Scheduler and Full keep published copies after writeback.
          const auto stage = aggregate ? uint32_t(w.op.stage) : 0u;
          shared->commit({w.op.version, 0, w.op.slot, stage});
          std::lock_guard lock(mutex);
          if (w.stage >= 0) {
            cascadekv_lane_slot(lane, w.stage);
            --occupied;
          }
          --writing;
          space.notify_all();
        }
        // Throttle new submissions only. Already issued writes must keep
        // making progress, even while the lane has a continuous read stream.
        size_t depth = write_depth;
        if (aggregate && !drain && !ready.empty() &&
            cascadekv_lane_busy(lane)) {
          depth = high_water || aged ? 1 : 0;
        }
        if (trace) {
          bool blocked = depth < write_depth && inflight.size() >= depth &&
                         inflight.size() < write_depth;
          if (blocked && deferred == Clock::time_point{})
            deferred = Clock::now();
          if (!blocked && deferred != Clock::time_point{}) {
            record('D', 0, stamp(deferred), stamp(deferred),
                   stamp(Clock::now()));
            deferred = {};
          }
        }
        while (!ready.empty() && inflight.size() < depth) {
          auto& w = ready.front();
          auto buf = w.op.stage ? window(w.op) : slots[w.stage];
          uint64_t id;
          if (trace) w.submitted = Clock::now();
          int rc = ckv_write(client, storage_id(w.op), buf.ref, buf.offset, 0,
                             bytes, &id);
          if (rc == -ENOSPC || rc == -EAGAIN) break;
          check(rc, "submit write");
          inflight.emplace(id, w);
          oldest = std::min(oldest, w.staged);
          ready.pop_front();
        }
      }
    } catch (const std::exception& e) {
      std::fprintf(stderr, "CKV_ERROR %s\n", e.what());
      std::lock_guard lock(mutex);
      error = std::current_exception();
      cascadekv_lane_abort(lane);
      space.notify_all();
    }
  }

  size_t read_slots(const Op* ops, size_t count) const {
    // Even an overflow MLA read borrows a shared mapping.
    return shared_mla ? 0 : private_slots(ops, count);
  }
  void restore(const std::vector<Op>& reads, int reader, uint64_t sequence) {
    for (size_t i = 0; i < reads.size();) {
      // Both MLA ranks use only shared read windows. Never size a read
      // batch by the number of private write slots (zero on rank 1).
      const size_t count = (concurrency || shared_mla)
                               ? reads.size() - i
                               : std::min(reads.size() - i, slots.size());
      std::vector<Input> inputs(count);
      std::vector<int64_t> map(count * kBlock);
      auto* ops = reads.data() + i;
      i += count;
      for (size_t k = 0; k < count; ++k)
        mapping(ops[k], map.data() + k * kBlock);
      std::vector<Row> rows;
      if (trace || bandwidth) rows.resize(count * std::max(1, parts));
      Request* req;
      {
        std::unique_lock lock(mutex);
        healthy();
        if (!concurrency) wait_for(lock, read_slots(ops, count));
        for (size_t k = 0; k < count; ++k) {
          auto& op = ops[k];
          if (!op.lease) throw std::runtime_error("missing read lease");
          inputs[k] = {op.stage ? 0 : storage_id(op), bytes, k * kBlock, kBlock,
                       op.skip};
          inputs[k].chunk_bytes = chunk;
          if (op.stage) inputs[k].window = window(op);
#ifdef CKV_URING
          // A pooled read stays leased until both H2D copies retire.
          if (op.flight) {
            auto offset = ckv::Profile::mla_slot(op.flight) * bytes;
            if (!shared_mla || op.stage || offset + bytes > shared_bytes)
              throw std::runtime_error("invalid pooled MLA read");
            inputs[k].window = {uintptr_t(shared_base) + offset, op.flight, offset};
          } else if (!op.stage && (shared_mla || (page_layout &&
                     (inputs[k].block_id >> 32) < unsigned(g.ranks)))) {
            // Qwen page splits and overflow MLA reads use sparse windows.
            inputs[k].window = borrow_split(inputs[k].block_id);
          } else if (!op.stage) {
            inputs[k].disk_pin = {op.version, op.lease, op.slot};
          }
#else
          if (!op.stage) inputs[k].disk_pin = {op.version, op.lease, op.slot};
          if (op.flight) {
            uint64_t offset = ckv::window_index(op.flight) * bytes;
            uint64_t span = bytes;
            if (page_layout) {
              const auto writer = inputs[k].block_id >> 32;
              if (!ckv::Profile::page_tp(writer) || writer >= unsigned(g.ranks))
                throw std::runtime_error("invalid shared page writer");
              const auto ratio = g.ranks / writer;
              span = bytes * ratio;
              offset = offset * g.ranks + (g.rank / ratio) * span;
            }
            if ((!replicated && !page_layout) || offset + span > shared_bytes)
              throw std::runtime_error("invalid shared read");
            inputs[k].window = {uintptr_t(shared_base) + offset, op.flight, offset};
          }
#endif
        }
        req = cascadekv_lane_restore(parts, lane, queue, inputs.data(), count,
                                     map.data(), map.size());
        if (!req) throw std::runtime_error("cannot enqueue restore");
        needs_fence = true;
      }
      if (!parts) {
        int bad = cascadekv_lane_wait_cpu(lane, req);
        try {
          check(bad, "read");
          barrier->wait_cpu(g.rank, reader, sequence);
        } catch (...) {
          cascadekv_lane_finish(lane, req, nullptr, nullptr, nullptr, nullptr,
                                1);
          throw;
        }
      }
      int rc =
          cascadekv_lane_finish(lane, req, rows.empty() ? nullptr : rows.data(),
                                nullptr, nullptr, nullptr, 0);
      check(rc, "restore");
      std::vector<ckv::Ticket> tickets;
      for (size_t k = 0; k < count; ++k)
        if (ops[k].stage || ops[k].flight)
          tickets.push_back({ops[k].version, ops[k].lease, ops[k].slot});
#ifdef CKV_URING
      if (page_layout || shared_mla) {
        std::lock_guard lock(mutex);
        for (size_t k = 0; k < count; ++k) {
          if (inputs[k].window.ref != 3) continue;
          return_split(inputs[k].block_id);
          tickets.push_back({ops[k].version, ops[k].lease, ops[k].slot});
        }
      }
#endif
      shared->buffer_done(tickets);
      // Emit paired SSD and GPU intervals once per completed restore.
      // Host hits and fused followers did not issue a physical read.
      using Sample = std::array<int64_t, 5>;
      std::vector<Sample> samples;
      if (bandwidth) samples.reserve(rows.size());
      int pieces = std::max(1, parts);
      for (size_t k = 0; k < rows.size(); ++k) {
        const auto& row = rows[k];
        auto length = std::min(chunk, bytes - (k % pieces) * chunk);
        if (page_layout && inputs[k / pieces].block_id &&
            (inputs[k / pieces].block_id >> 32) < unsigned(g.ranks))
          length *= g.ranks / (inputs[k / pieces].block_id >> 32);
        if (bandwidth && inputs[k / pieces].block_id && !row.joined)
          samples.push_back({static_cast<int64_t>(length), row.start, row.burst,
                             row.gpu.start, row.gpu.completed});
        if (!trace) continue;
        if (!inputs[k / pieces].block_id)
          record('H', length, row.queued, row.gpu.start, row.gpu.completed);
        else
          record(row.joined ? 'J' : 'R', length, row.queued, row.start,
                 row.burst);
        if (mla)
          record('G', length, row.gpu.queued, row.gpu.start, row.gpu.completed);
      }
      if (!samples.empty() &&
          std::fwrite(samples.data(), sizeof(Sample), samples.size(),
                      bandwidth.get()) != samples.size())
        throw std::runtime_error("cannot write bandwidth trace");
    }
  }

  // Admit in scheduler order on both ranks. Otherwise two differently ordered
  // CPU barriers can each hold all staging while waiting on the other rank.
  void read_loop(int id) noexcept {
    try {
      for (;;) {
        std::unique_lock lock(mutex);
        space.wait(lock, [&] {
          if (error || (closing && ready_reads.empty())) return true;
          if (ready_reads.empty()) return false;
          const auto& r = ready_reads.front();
          if (g.stage == Stage::Base && (writing || copying)) return false;
          return (parts || r.ticket % concurrency == uint64_t(id)) &&
                 occupied + r.slots <= slots.size();
        });
        if (error || ready_reads.empty()) return;
        auto r = std::move(ready_reads.front());
        ready_reads.pop_front();
        ++reading;
        occupied += r.slots;
        lock.unlock();
        space.notify_all();
        restore(r.ops, id, r.ticket + 1);
        lock.lock();
        --reading;
        occupied -= r.slots;
        ++retired;
        if (g.async) completed.push_back(std::move(r.rid));
        lock.unlock();
        space.notify_all();
      }
    } catch (...) {
      std::lock_guard lock(mutex);
      error = std::current_exception();
      space.notify_all();
    }
  }

  void mapping(const Op& op, int64_t* map) const {
    if (op.slot >= uint32_t(g.capacity) || op.skip >= kBlock)
      throw std::runtime_error("invalid cache op");
    for (int t = 0; t < kBlock; t += g.page) {
      int64_t page = op.pages[t / g.page];
      if (page >= g.blocks) throw std::out_of_range("device page");
      for (int i = 0; i < g.page; ++i) map[t + i] = page * g.page + i;
    }
  }

  void copy_out(const Op& op, int stage, device::Stream stream) {
    int64_t map[kBlock];
    mapping(op, map);
    auto dst =
        reinterpret_cast<char*>(op.stage ? window(op).host : slots[stage].host);
    if (outbound) {
      auto& slot = ring[next++ % ring.size()];
      if (device::can_wait_unrecorded || next > ring.size())
        check(device::wait_on(stream, slot.free), "reuse snapshot");
      check(layout.save(g, op, map, slot.gpu, true, stream), "pack snapshot");
      check(device::record(slot.ready, stream), "seal snapshot");
      check(device::wait_on(outbound, slot.ready), "wait snapshot");
      check(device::to_host(dst, slot.gpu, bytes, outbound), "snapshot D2H");
      check(device::record(slot.free, outbound), "release snapshot");
      return;
    }
    check(layout.save(g, op, map, dst, false, stream), "D2H");
  }
};

Worker::Worker(const Geometry& g) : s(std::make_unique<State>()) {
  s->init(g);
}
Worker::~Worker() = default;
uint64_t Worker::read_bytes() const {
  return ckv_read_bytes(s->client);
}
void Worker::flush() {
  std::unique_lock lock(s->mutex);
  s->space.wait(lock, [&] { return s->error || s->issued == s->retired; });
  s->healthy();
  s->drain(lock);
  if (s->needs_fence) {
    s->needs_fence = false;
    s->fence = true;
    cascadekv_lane_kick(s->lane);
  }
  s->space.wait(lock, [&] { return s->error || !s->fence; });
  s->healthy();
}
void Worker::save(const std::vector<Op>& writes, uint64_t stream_id) {
  if (writes.empty() || (s->replicated && s->g.rank != 0)) return;
  auto stream = reinterpret_cast<device::Stream>(stream_id);
  for (size_t i = 0; i < writes.size();) {
    size_t count = std::min(writes.size() - i, s->slots.size());
    auto needed = private_slots(writes.data() + i, count);
    {
      std::unique_lock lock(s->mutex);
      s->healthy();
      if (s->g.stage == Stage::Base)
        s->space.wait(lock, [&] { return s->error || !s->reading; });
      s->healthy();
      s->wait_for(lock, needed);
      s->occupied += needed;
      s->copying = true;
    }
    auto copy_start = s->trace ? Clock::now() : Clock::time_point{};
    std::vector<Write> group;
    device::Event done = nullptr, guard = nullptr;
    try {
      group.reserve(count);
      for (size_t k = 0; k < count; ++k) {
        auto& op = writes[i++];
        int slot = -1;
        if (!op.stage) {
          slot = cascadekv_lane_slot(s->lane, -1);
          if (slot < 0) throw std::runtime_error("no staging space for save");
        }
        group.push_back({op, slot});
        s->copy_out(op, slot, stream);
      }
      if (s->aggregate) {
        check(device::create_event(&done), "create save fence");
        auto rc = device::record(done, s->outbound ? s->outbound : stream);
        // Snapshot sources are reusable after the final gather. A direct
        // copy holds the source pages until D2H completes.
        auto pages_ready =
            s->outbound ? s->ring[(s->next - 1) % s->ring.size()].ready : done;
        if (!s->destinations.empty()) {
          guard = pages_ready;
        } else {
          for (auto h2d : s->streams) {
            if (rc != 0) break;
            rc = device::wait_on(h2d, pages_ready);
          }
        }
        check(rc, "order restore after save");
      } else {
        check(device::drain(stream), "save fence");
      }
      {
        std::lock_guard lock(s->mutex);
        s->healthy();
        if (done) {
          auto& copy = s->pending_copies.emplace_back();
          copy = {done, copy_start, std::move(group), guard};
        } else {
          s->publish(group, copy_start);
        }
        s->writing += count;
        s->copying = false;
      }
    } catch (...) {
      // A partial gather or D2H may still own the last borrowed slot.
      // Fail this worker, then return private storage only after both streams drain.
      {
        std::lock_guard lock(s->mutex);
        if (!s->error) s->error = std::current_exception();
        s->copying = false;
      }
      s->space.notify_all();
      auto rc = device::drain(stream);
      auto d2h = s->outbound ? device::drain(s->outbound) : 0;
      if (done) device::destroy_event(done);
      if (rc == 0 && d2h == 0) {
        std::lock_guard lock(s->mutex);
        for (const auto& w : group)
          if (w.stage >= 0) cascadekv_lane_slot(s->lane, w.stage);
        s->occupied -= needed;
      }
      throw;
    }
    cascadekv_lane_kick(s->lane);
    if (s->g.stage == Stage::Base) {
      std::unique_lock lock(s->mutex);
      s->drain(lock);
    }
  }
}
void Worker::restore(const std::vector<Op>& reads) {
  if (reads.empty()) {
    std::lock_guard lock(s->mutex);
    s->healthy();
    return;
  }
  if (s->concurrency)
    throw std::logic_error("request groups required for this restore mode");
  s->ensure_barrier();
  s->restore(reads, 0, 0);
}

void Worker::submit(std::vector<Op> reads,
                    const std::vector<ReadGroup>& groups) {
  if (!s->concurrency) throw std::logic_error("unexpected grouped restore");
  size_t offset = 0;
  std::vector<size_t> charges;
  charges.reserve(groups.size());
  for (const auto& [rid, n] : groups) {
    if (!n || n > reads.size() - offset)
      throw std::invalid_argument("invalid request group");
    charges.push_back(s->read_slots(reads.data() + offset, n));
    if (charges.back() > s->slots.size())
      throw std::invalid_argument("insufficient staging: request needs " +
                                  std::to_string(charges.back()) +
                                  " private blocks, rank has " +
                                  std::to_string(s->slots.size()));
    offset += n;
  }
  if (offset != reads.size()) throw std::invalid_argument("missing read group");
  s->ensure_barrier();
  std::unique_lock lock(s->mutex);
  s->healthy();
  s->protect_sources(reads);
  offset = 0;
  auto charge = charges.begin();
  for (const auto& [rid, n] : groups) {
    auto begin = reads.begin() + offset;
    s->ready_reads.push_back({*charge++, s->issued++, rid, {begin, begin + n}});
    offset += n;
  }
  s->space.notify_all();
  if (!s->g.async) {
    s->space.wait(lock, [&] { return s->error || s->issued == s->retired; });
    s->healthy();
  }
}

std::vector<std::string> Worker::finished() {
  std::lock_guard lock(s->mutex);
  s->healthy();
  std::vector<std::string> out;
  out.swap(s->completed);
  return out;
}
}  // namespace cascadekv
