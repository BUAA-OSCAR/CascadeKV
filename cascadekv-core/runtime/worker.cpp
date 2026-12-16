// SPDX-License-Identifier: Apache-2.0
#include "worker.h"
#include "ckv/profile.h"
#include "ckv/flight.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "cuda/cross_layer.h"
#include "cuda/mla.h"
#include "transfer.h"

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
  ckv_io_t* client = nullptr;
  Queue* queue = nullptr;
  Lane* lane = nullptr;
  void* base = nullptr;
  uint64_t ref = 0, bytes = 0, unit = 0;
  bool pinned = false, mla = false;
  int parts = 1;
  uint64_t chunk = 0;
  std::vector<Region> slots;
  std::unique_ptr<ckv::Metadata> shared;
  bool replicated = false;
  void* shared_base = nullptr;
  uint64_t shared_bytes = 0;
  void* write_base = nullptr;
  uint64_t write_bytes = 0;
  uint64_t storage_id(const Op& op) const {
    return shared->extent(op.slot, op.version);
  }
  Region window(const Op& op) const {
    auto shard = replicated ? op.stage - 1 : (op.stage - 1) * g.ranks + g.rank;
    if (op.flight || shard >= write_bytes / bytes)
      throw std::runtime_error("invalid shared staging window");
    auto offset = shard * bytes;
    return {uintptr_t(write_base) + offset, CKV_WRITE_REGION, offset};
  }
  cudaStream_t streams[2]{};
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
    cudaEvent_t done;
    Clock::time_point started;
    std::vector<Write> batch;
  };
  std::deque<Copy> pending_copies;
  struct Snapshot {
    void* gpu = nullptr;
    cudaEvent_t ready = nullptr, free = nullptr;
  };
  std::vector<Snapshot> ring;
  size_t next = 0;
  cudaStream_t outbound = nullptr;
  std::exception_ptr error;
  std::unique_ptr<std::FILE, decltype(&std::fclose)> trace{nullptr,
                                                           std::fclose};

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
    mla = g.pools.size() > 1;
    if (g.page < 16 || kBlock % g.page || g.layers < 1 || g.width < 1 ||
        g.blocks < 1 || g.rank < 0 || g.rank >= g.ranks || g.capacity < 1 ||
        g.pools.empty() || (mla && int(g.pools.size()) != g.layers))
      throw std::invalid_argument("bad KV geometry");
    if (auto* prefix = std::getenv("CASCADEKV_IO_TRACE"); prefix && *prefix) {
      auto path = std::string(prefix) + "." + std::to_string(g.rank) + ".csv";
      trace.reset(std::fopen(path.c_str(), "wx"));
      if (!trace) throw std::runtime_error("cannot create " + path);
      std::setvbuf(trace.get(), nullptr, _IOLBF, 0);
      std::fputs("kind,bytes,queued_ns,start_ns,end_ns\n", trace.get());
    }
    check(cudaSetDevice(g.device), "select device");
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

    bytes = uint64_t(g.layers) * g.width * kBlock * (mla ? 1 : 2);
    unit = m.io_unit_size;
    if (!unit || bytes % unit || bytes % 4096 || bytes != m.block_bytes ||
        m.capacity_bytes / bytes < uint64_t(g.capacity) ||
        g.staging_bytes < bytes)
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
      if (!chunk || chunk % unit || chunk > bytes ||
          (bytes - 1) / chunk >= ckv::max_pieces)
        throw std::invalid_argument("invalid NVMe chunk size");
      parts = 1 + (bytes - 1) / chunk;
    }
    std::fprintf(stderr,
                 "CascadeKV rank %d block=%lu target=%lu chunk=%lu parts=%d "
                 "read_qd=%u\n",
                 g.rank, bytes, m.chunk_bytes, chunk, parts,
                 parts ? m.read_qd : 1u);
    // Scheduler and Full share the write path regardless of read chunking.
    if (aggregate && g.width % 16 == 0 && (!mla || g.layers <= 64)) {
      check(cudaStreamCreateWithFlags(&outbound, cudaStreamNonBlocking),
            "D2H stream");
      // One 2048-token prefill step, bounded by the host staging pool.
      ring.resize(std::min<size_t>(8, g.staging_bytes / bytes));
      for (auto& slot : ring) {
        check(cudaMalloc(&slot.gpu, bytes), "save snapshot");
        check(cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming),
              "snapshot ready");
        check(cudaEventCreateWithFlags(&slot.free, cudaEventDisableTiming),
              "snapshot free");
      }
    }
    std::fprintf(stderr,
                 "CascadeKV rank %d async_restore=%d snapshot_slots=%zu\n",
                 g.rank, int(g.async), ring.size());
    check(ckv_alloc(client, g.staging_bytes, &base, &ref), "allocate staging");
    check(cudaHostRegister(base, g.staging_bytes, 0), "pin staging");
    pinned = true;
    if (m.write_bytes) {
      check(cudaHostRegister(m.write_base, m.write_bytes, 0),
            "pin shared write staging");
      write_base = m.write_base;
      write_bytes = m.write_bytes;
    }
    if (m.shared_bytes) {
      check(cudaHostRegister(m.shared_base, m.shared_bytes, 0),
            "pin shared MLA staging");
      shared_base = m.shared_base;
      shared_bytes = m.shared_bytes;
    }
    for (uint64_t off = 0; off + bytes <= g.staging_bytes; off += bytes)
      slots.push_back({uintptr_t(base) + off, ref, off});
    lane = parts ? cascadekv_lane_create(client, slots.data(), slots.size(),
                                         m.read_qd)
                 : cascadekv_lane_create_serial(client, slots.data(),
                                                slots.size());
    if (!lane) throw std::runtime_error("cannot allocate read lane");
    uint64_t stream_ids[2], scratch_ids[2]{};
    for (int i = 0; i < 2; ++i) {
      check(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking),
            "create CUDA stream");
      stream_ids[i] = uintptr_t(streams[i]);
      if (mla) {
        check(cudaMalloc(&scratch[i], bytes), "allocate scatter scratch");
        scratch_ids[i] = uintptr_t(scratch[i]);
      }
    }
    // During async prefill, let vLLM's small block-table copies run between
    // KV batches. Each cross-layer stream waits for its own batch to finish.
    const int cross_depth = g.async && aggregate ? 1 : 4;
    queue =
        mla ? cascadekv_mla_queue_create_pipelined(
                  g.pools.data(), g.layers, g.width, int64_t(g.blocks) * g.page,
                  g.device, 4, stream_ids, scratch_ids, bytes, 4)
            : cascadekv_cross_queue_create_pipelined(
                  reinterpret_cast<void*>(g.pools[0]), g.layers, g.width,
                  g.blocks, g.device, 4, stream_ids, g.page, 1, cross_depth);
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
      cudaEventSynchronize(copy.done);
      cudaEventDestroy(copy.done);
    }
    if (outbound) cudaStreamSynchronize(outbound);
    for (auto& slot : ring) {
      if (slot.ready) cudaEventDestroy(slot.ready);
      if (slot.free) cudaEventDestroy(slot.free);
      if (slot.gpu) cudaFree(slot.gpu);
    }
    if (outbound) cudaStreamDestroy(outbound);
    if (queue) cascadekv_queue_destroy(queue);
    if (lane) cascadekv_lane_destroy(lane);
    for (auto p : scratch)
      if (p) cudaFree(p);
    for (auto stream : streams)
      if (stream) cudaStreamDestroy(stream);
    if (write_base) cudaHostUnregister(write_base);
    if (shared_base) cudaHostUnregister(shared_base);
    if (pinned) cudaHostUnregister(base);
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
      auto status = cudaEventQuery(event);
      lock.lock();
      if (status == cudaErrorNotReady) return;
      check(status, "D2H completion");
      auto& copy = pending_copies.front();
      publish(copy.batch, copy.started);
      pending_copies.pop_front();
      check(cudaEventDestroy(event), "D2H event release");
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
      if (aggregate) check(cudaSetDevice(g.device), "writeback GPU");
      // Base issues one block at a time even when a step saves many blocks.
      const size_t write_depth = g.stage == Stage::Base ? 1 : 4;
      std::deque<Write> ready;
      std::unordered_map<uint64_t, Write> inflight;
      ckv_result out[CKV_IO_BURST];
      Clock::time_point deferred{}, admin{};
      for (;;) {
        if (Clock::now() >= admin) {
          check(ckv_maintain(client), "NVMe admin");
          admin = Clock::now() + 500ms;
        }
        bool pending, drain, high_water;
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
          high_water = occupied * 4 >= slots.size() * 3 ||
                       (!ready_reads.empty() &&
                        occupied + ready_reads.front().slots > slots.size());
          auto now = Clock::now();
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
        int n = cascadekv_lane_drive(lane, out, idle);
        if (n < 0) check(n, "poll NVMe");
        shared->read_done(completed_reads(lane));
        for (int i = 0; i < n; ++i) {
          auto& result = out[i];
          auto it = inflight.find(result.request_id);
          if (it == inflight.end())
            throw std::runtime_error("unknown NVMe completion");
          auto w = it->second;
          inflight.erase(it);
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
          depth = high_water || Clock::now() - ready.front().staged >= 100ms
                      ? 1
                      : 0;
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

  void restore(const std::vector<Op>& reads, int reader, uint64_t sequence) {
    for (size_t i = 0; i < reads.size();) {
      // A grouped restore has already reserved its entire private footprint.
      size_t count =
          concurrency ? reads.size() : std::min(reads.size() - i, slots.size());
      std::vector<Input> inputs(count);
      std::vector<int64_t> map(count * kBlock);
      auto* ops = reads.data() + i;
      i += count;
      for (size_t k = 0; k < count; ++k)
        mapping(ops[k], map.data() + k * kBlock);
      std::vector<Row> rows;
      if (trace) rows.resize(count * std::max(1, parts));
      Request* req;
      {
        std::unique_lock lock(mutex);
        healthy();
        if (!concurrency) wait_for(lock, private_slots(ops, count));
        for (size_t k = 0; k < count; ++k) {
          auto& op = ops[k];
          if (!op.lease) throw std::runtime_error("missing read lease");
          inputs[k] = {op.stage ? 0 : storage_id(op), bytes, k * kBlock, kBlock,
                       op.skip};
          inputs[k].chunk_bytes = chunk;
          if (!op.stage) inputs[k].disk_pin = {op.version, op.lease, op.slot};
          if (op.stage) {
            inputs[k].window = window(op);
          }
          if (op.flight) {
            auto offset = ckv::window_index(op.flight) * bytes;
            if (!replicated || offset + bytes > shared_bytes)
              throw std::runtime_error("invalid shared MLA read");
            inputs[k].window = {uintptr_t(shared_base) + offset, op.flight,
                                offset};
          }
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
      int rc = cascadekv_lane_finish(lane, req, trace ? rows.data() : nullptr,
                                     nullptr, nullptr, nullptr, 0);
      check(rc, "restore");
      std::vector<ckv::Ticket> tickets;
      for (size_t k = 0; k < count; ++k)
        if (ops[k].stage || ops[k].flight)
          tickets.push_back({ops[k].version, ops[k].lease, ops[k].slot});
      shared->buffer_done(tickets);
      int pieces = std::max(1, parts);
      for (size_t k = 0; k < rows.size(); ++k) {
        const auto& row = rows[k];
        auto length = std::min(chunk, bytes - (k % pieces) * chunk);
        if (!inputs[k / pieces].block_id)
          record('H', length, row.queued, row.gpu.start, row.gpu.completed);
        else
          record(row.joined ? 'J' : 'R', length, row.queued, row.start,
                 row.burst);
        if (mla)
          record('G', length, row.gpu.queued, row.gpu.start, row.gpu.completed);
      }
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
      if (page >= g.blocks) throw std::out_of_range("GPU page");
      for (int i = 0; i < g.page; ++i) map[t + i] = page * g.page + i;
    }
  }

  void copy_out(const Op& op, int stage, cudaStream_t stream) {
    int64_t map[kBlock];
    mapping(op, map);
    auto dst =
        reinterpret_cast<char*>(op.stage ? window(op).host : slots[stage].host);
    if (outbound) {
      auto& slot = ring[next++ % ring.size()];
      check(cudaStreamWaitEvent(stream, slot.free, 0), "reuse snapshot");
      check(GatherSnapshot(g.pools.data(), mla, g.layers, g.width, g.page,
                           op.pages.data(), slot.gpu, stream),
            "pack snapshot");
      check(cudaEventRecord(slot.ready, stream), "seal snapshot");
      check(cudaStreamWaitEvent(outbound, slot.ready, 0), "wait snapshot");
      check(cudaMemcpyAsync(dst, slot.gpu, bytes, cudaMemcpyDeviceToHost,
                            outbound),
            "snapshot D2H");
      check(cudaEventRecord(slot.free, outbound), "release snapshot");
      return;
    }
    if (!mla) {
      uint64_t copies = 0;
      check(cascadekv_cross_layer_dma_batch(
                reinterpret_cast<void*>(g.pools[0]), dst, map, g.layers, kBlock,
                g.width, g.blocks, g.page, 0, 0, g.device, stream, &copies),
            "D2H");
      return;
    }
    for (int t = 0; t < kBlock;) {
      int end = t + 1;
      while (end < kBlock && map[end] == map[end - 1] + 1) ++end;
      for (int layer = 0; layer < g.layers; ++layer) {
        auto from =
            reinterpret_cast<const char*>(g.pools[layer]) + map[t] * g.width;
        check(cudaMemcpyAsync(dst + (layer * kBlock + t) * g.width, from,
                              (end - t) * g.width, cudaMemcpyDeviceToHost,
                              stream),
              "MLA D2H");
      }
      t = end;
    }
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
  auto stream = reinterpret_cast<cudaStream_t>(stream_id);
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
    cudaEvent_t done = nullptr;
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
        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming),
              "create save fence");
        auto rc = cudaEventRecord(done, s->outbound ? s->outbound : stream);
        // Only the producer touches the ring cursor. Fence future H2D on
        // the final gather, leaving SSD reads and snapshot D2H independent.
        // Direct copies still own the original pages until D2H completes.
        auto pages_ready =
            s->outbound ? s->ring[(s->next - 1) % s->ring.size()].ready : done;
        for (auto h2d : s->streams) {
          if (rc != cudaSuccess) break;
          rc = cudaStreamWaitEvent(h2d, pages_ready, 0);
        }
        check(rc, "order restore after save");
      } else {
        check(cudaStreamSynchronize(stream), "save fence");
      }
      {
        std::lock_guard lock(s->mutex);
        s->healthy();
        if (done) {
          auto& copy = s->pending_copies.emplace_back();
          copy = {done, copy_start, std::move(group)};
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
      auto rc = cudaStreamSynchronize(stream);
      auto d2h = s->outbound ? cudaStreamSynchronize(s->outbound) : cudaSuccess;
      if (done) cudaEventDestroy(done);
      if (rc == cudaSuccess && d2h == cudaSuccess) {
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
    charges.push_back(private_slots(reads.data() + offset, n));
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
