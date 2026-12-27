// SPDX-License-Identifier: Apache-2.0
#include "transfer.h"

#include "backend.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace cascadekv {
using Lock = std::unique_lock<std::mutex>;
constexpr int kStreams = 2;

int64_t Now() {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch())
      .count();
}

struct Job;
void FinishNative(Job* j);

struct BlockState {
  device::Mapping map;
  device::Block input;
  ckv::Ticket ticket;
  int pending;
};
struct Job {
  BlockState* block;
  Profile profile{};
  FenceTiming fence{};
  Lane* lane = nullptr;
  Request* request = nullptr;
  int slot = -1;
  bool leased = false;
  Row io{};
  uint64_t block_id, buffer_ref, buffer_offset, bytes, block_offset, rid;
  Result result{};
#ifdef CKV_URING
  // Admission is held through GPU retirement, even when reads finish out of
  // order.
  uint64_t credit = 0;
#endif
  int64_t priority = 0;
  Job* next = nullptr;
};

// The lane and its requests own all jobs. This queue only links them.
struct Fifo {
  Job *head = nullptr, *tail = nullptr;
  void Push(Job* job) {
    job->next = nullptr;
    if (tail)
      tail->next = job;
    else
      head = job;
    tail = job;
  }
  void PushReady(Job* j) {
    // A delayed read from an older request may overtake a newer ready
    // request. Do not wait for a missing piece, or reorder a request's peers.
    if (!j->priority || !tail || tail->priority <= j->priority) {
      Push(j);
      return;
    }
    Job** pos = &head;
    while (*pos && (*pos)->priority <= j->priority) pos = &(*pos)->next;
    j->next = *pos;
    *pos = j;
  }
  Job* Pop() {
    Job* job = head;
    head = head->next;
    if (!head) tail = nullptr;
    return job;
  }
};

// A slot stays occupied until its waiter has consumed the event. All H2D
// launches and scratch-buffer reuse are ordered on the same device stream.
struct Flight {
  device::Event event = nullptr;
  device::Event marks[3 * kBatch]{};
  Job* jobs[kBatch];
  int count, status;
};

struct Pipeline {
  Flight slots[kMaxDepth];
  std::condition_variable recorded, space;
  uint64_t issued = 0, retired = 0;
  bool sealed = false;
};

struct Queue {
  int depth = 1;
  Pipeline pipes[kStreams];
  std::thread waiters[kStreams];
  device::Transfer transfer;
  int device, batch;
  std::mutex mu;
  std::condition_variable ready;
  Fifo pending;
  bool stopping = false;
  std::thread workers[kStreams];

  ~Queue() {
    {
      Lock lock(mu);
      stopping = true;
    }
    ready.notify_all();
    for (auto& t : workers)
      if (t.joinable()) t.join();
    // Also handles partial startup if spawning one of the submitters failed.
    for (auto& p : pipes) {
      Lock lock(mu);
      p.sealed = true;
      p.recorded.notify_one();
    }
    for (auto& t : waiters)
      if (t.joinable()) t.join();
  }

  // Only the waiter holds a reference to an issued slot during synchronization.
  // Do not hold the queue mutex over device calls.
  void Finish(Flight& slot, int index, device::Stream stream) {
    const auto wait_start = Now();
    int rc = slot.status;
    if (!rc) {
      rc = device::wait(slot.event);
      if (rc) device::drain(stream);
    }
    const auto completed = Now();
    if (!rc && transfer.trace) {
      for (int i = 0; i < slot.count; ++i) {
        Job* job = slot.jobs[i];
        if (job->result.copies)
          device::measure(slot.marks + 3 * i, job->profile.dma_ns,
                          job->profile.scatter_ns);
      }
    }
    // Signal only the owning request. Each in-flight slot has a single waiter.
    for (int i = 0; i < slot.count; ++i) {
      Job* job = slot.jobs[i];
      job->result.completed = completed;
      job->result.status = rc;
      job->fence = {wait_start, index};
      FinishNative(job);
    }
  }

  static void Exit(Pipeline& p) {
    for (auto& slot : p.slots) {
      if (slot.event) device::destroy_event(slot.event);
      for (auto mark : slot.marks)
        if (mark) device::destroy_event(mark);
    }
  }

  void Retire(int index, device::Stream stream) {
    auto& p = pipes[index];
    device::select(device);
    for (;;) {
      Lock lock(mu);
      p.recorded.wait(lock, [&] { return p.retired < p.issued || p.sealed; });
      if (p.retired == p.issued) break;
      auto& slot = p.slots[p.retired % depth];
      lock.unlock();
      Finish(slot, index, stream);
      lock.lock();
      ++p.retired;
      p.space.notify_one();
    }
    Exit(p);
  }

  void Work(int index, device::Stream stream, void* scratch) {
    auto& p = pipes[index];
    int init = device::select(device);
    for (int i = 0; !init && i < depth; ++i)
      init = device::create_event(&p.slots[i].event);
    if (transfer.trace) {
      for (int i = 0; !init && i < depth; ++i)
        for (int k = 0; !init && k < 3 * batch; ++k)
          init = device::create_timer(&p.slots[i].marks[k]);
    }
    for (;;) {
      device::Block blocks[kBatch];
      int n = 0;
      int64_t dequeued;
      auto& slot = p.slots[p.issued % depth];
      auto& jobs = slot.jobs;
      {
        Lock lock(mu);
        p.space.wait(lock,
                     [&] { return p.issued - p.retired < uint64_t(depth); });
        ready.wait(lock, [&] { return stopping || pending.head; });
        if (!pending.head) break;
        while (pending.head && n < batch) {
          jobs[n] = pending.Pop();
          blocks[n] = jobs[n]->block->input;
          ++n;
        }
        dequeued = Now();
      }

      TransferRange ranges[kBatch];
      for (int i = 0; i < n; ++i)
        ranges[i] = {jobs[i]->block_offset, jobs[i]->bytes};
#ifdef CKV_URING
      for (int i = 0; i < n; ++i)
        blocks[i].writer_tp = uint32_t(jobs[i]->block_id >> 32);
#endif
      const auto start = Now();
      int rc = init ? init
                    : transfer.submit(blocks, ranges, n, stream, scratch,
                                      transfer.trace ? slot.marks : nullptr);
      const auto submitted = Now();
      if (!rc) rc = device::record(slot.event, stream);
      const auto recorded = Now();
      if (rc && !init) {
        // A partial launch without a fence must drain before publishing it.
        int drain = device::drain(stream);
        if (drain) rc = drain;
      }
      slot.status = rc;
      slot.count = n;
      for (int i = 0; i < n; ++i) {
        auto& r = jobs[i]->result;
        r = {r.id,      rc,       static_cast<int64_t>(blocks[i].copies),
             r.queued,  dequeued, start,
             submitted, recorded, 0,
             n,         i};
      }
      if (depth == 1) {
        Finish(slot, index, stream);
      } else {
        Lock lock(mu);
        ++p.issued;
        p.recorded.notify_one();
      }
    }
    if (depth == 1) {
      Exit(p);
    } else {
      Lock lock(mu);
      p.sealed = true;
      p.recorded.notify_one();
    }
  }
};
struct Request {
  Queue* queue;
  int remaining;
  bool ablation;
  int64_t notified;
  std::condition_variable done;
  std::vector<Job*> jobs;
  std::vector<Job> pieces;
  std::vector<BlockState> blocks;
  Request* next = nullptr;
};

struct Lane {
  ckv_io_t* client;
  int64_t foreign = 0, last_poll = 0;
  std::mutex mu;
  std::condition_variable wake;
  bool interrupt = false;
  std::vector<Region> regions;
  std::unique_ptr<Job[]> jobs;
  std::vector<int> free;
  std::vector<Job*> outstanding;
  std::vector<ckv::Ticket> completed;
  std::vector<std::unique_ptr<Request>> requests;
  Request* recycled = nullptr;
  int peak = 0;
  Job* first = nullptr;
  Job* last = nullptr;

#ifdef CKV_URING
  // Keep the byte limit through GPU retirement, independently of SSD QD.
  uint64_t budget = 0;
  size_t mla_waiters = 0;
#endif
  unsigned read_qd;
#ifdef CKV_URING
  uint64_t used = 0;
#endif

  bool serial_reads = false;
  // CC keeps one eligible block per request. Other requests may issue
  // immediately, even while this request waits for a completion.
  void Enqueue(Job* j) {
    if (last)
      last->next = j;
    else
      first = j;
    last = j;
  }

  bool Blocked() const {
    if (!first) return false;
    if (!first->priority || !first->block_id) return false;
#ifdef CKV_URING
    return outstanding.size() - mla_waiters >= read_qd ||
           (budget && used && first->bytes > budget - std::min(used, budget));
#else
    return outstanding.size() >= read_qd;
#endif
  }

  void Complete(Job* j, int status) {
#ifdef CKV_URING
    if (j->credit) {
      used -= j->credit;
      j->credit = 0;
      if (first) wake.notify_one();
    }
#endif
    // Caller holds mu. Never touch j after notifying its waiter outside mu.
    j->result.status = status;
    if (--j->request->remaining == 0) {
      j->request->notified = Now();
      j->request->done.notify_one();
    }
  }
};

#ifdef CKV_URING
void set_read_budget(Lane* lane, uint64_t bytes) {
  lane->budget = bytes;
}
#endif

void FinishNative(Job* j) {
  Lock guard(j->lane->mu);
  j->lane->Complete(j, j->result.status);
}

extern "C" Lane* cascadekv_lane_create(ckv_io_t* client, const Region* slots,
                                       int count, unsigned read_qd) {
#ifdef CKV_URING
  // A read-only MLA consumer borrows every host buffer from its peer.
  if (count < 0 || (count && !slots)) return nullptr;
#else
  if (!slots || count < 1) return nullptr;
#endif
  if (!client || !read_qd || read_qd > CKV_MAX_INFLIGHT)
    return nullptr;
  try {
    auto lane = std::make_unique<Lane>();
    lane->client = client;
    lane->read_qd = read_qd;
    if (count) {
      lane->regions.assign(slots, slots + count);
      lane->jobs = std::make_unique<Job[]>(count);
    }
    lane->outstanding.reserve(count);
    lane->completed.reserve(CKV_IO_BURST);
    lane->free.reserve(count);
    for (int i = 0; i < count; i++) {
      lane->jobs[i].lane = lane.get();
      lane->jobs[i].slot = i;
      lane->free.push_back(i);
    }
    return lane.release();
  } catch (...) {
    return nullptr;
  }
}
// Configure serial reads before publishing the lane to the I/O owner. Keep the
// entire request staged even though only one block may be read at a time.
extern "C" Lane* cascadekv_lane_create_serial(ckv_io_t* client,
                                              const Region* slots, int count) {
  Lane* lane = cascadekv_lane_create(client, slots, count, 1);
  if (lane) lane->serial_reads = true;
  return lane;
}

extern "C" void cascadekv_lane_destroy(Lane* lane) {
  delete lane;
}

// Ordinary writes and rolling reads share the same staging budget.
extern "C" int cascadekv_lane_slot(Lane* l, int index) {
  Lock guard(l->mu);
  if (index >= 0) {
    if (index >= static_cast<int>(l->regions.size()) || !l->jobs[index].leased)
      return -1;
    l->jobs[index].leased = false;
    l->free.push_back(index);
    return index;
  }
  if (l->free.empty()) return -1;
  int i = l->free.back();
  l->free.pop_back();
  l->jobs[i].leased = true;
  return i;
}

static Request* Begin(int parts, Lane* l, Queue* q, const Input* items, int n,
                      const int64_t* map, int64_t len) {
  // Zero holds every block on CPU until the request-wide barrier.
  // A single chunk still observes the shared read depth.
  const bool chunked = parts != 0;
  if (!chunked) parts = 1;
  if (!l || !q || !map || !items || n <= 0 || len < 0 || parts < 1 ||
      n > INT32_MAX / parts)
    return nullptr;
  int borrowed = 0;
  for (int i = 0; i < n; i++) {
    const auto& d = items[i];
    if (!d.block_id && (!d.window.host || d.window.ref != CKV_WRITE_REGION))
      return nullptr;
    if (d.window.host) ++borrowed;
    if (parts > 1) {
      auto piece = d.chunk_bytes ? d.chunk_bytes : d.bytes / parts;
      if (d.tokens != 256 || !piece || (piece | d.bytes) % 4096 ||
          d.bytes != d.tokens * q->transfer.token_bytes() ||
          (d.bytes - 1) / piece + 1 != uint64_t(parts))
        return nullptr;
    }
    if (!d.bytes || !d.tokens || d.tokens > kBlock || d.skip > d.tokens ||
        d.start > static_cast<uint64_t>(len) ||
        d.tokens > static_cast<uint64_t>(len) - d.start)
      return nullptr;
  }
  Lock guard(l->mu);
  if (l->free.size() < static_cast<size_t>(n - borrowed)) return nullptr;
  Request* req;
  try {
    if (!l->recycled) {
      l->requests.push_back(std::make_unique<Request>());
      l->recycled = l->requests.back().get();
    }
    req = l->recycled;
    req->jobs.reserve(n * parts);
    req->blocks.resize(n);
    req->pieces.resize(n * (parts - 1) + borrowed);
    l->outstanding.reserve(l->regions.size() * parts);
  } catch (...) {
    return nullptr;
  }
  l->recycled = req->next;
  req->queue = q;
  req->remaining = n * parts;
  req->ablation = !chunked;
  const auto priority = chunked ? Now() : 0;
  for (int i = 0; i < n; ++i) {
    const auto& d = items[i];
    int idx = -1;
    Job* head;
    // All chunks borrow one immutable mapping until the request retires.
    auto& block = req->blocks[i];
    block.ticket = d.disk_pin;
    block.pending = parts;
    if (d.window.host) {
      // Shared staging and MLA windows both have their own host storage.
      head = &req->pieces[n * (parts - 1) + --borrowed];
    } else {
      idx = l->free.back();
      l->free.pop_back();
      head = &l->jobs[idx];
    }
    const auto& s = d.window.host ? d.window : l->regions[idx];
    block.input = block.map.prepare(reinterpret_cast<void*>(s.host),
                                    map + d.start, d.tokens, d.skip);
    auto bytes = parts > 1 && d.chunk_bytes ? d.chunk_bytes : d.bytes / parts;
    for (int part = 0; part < parts; ++part) {
      Job* j = !part ? head : &req->pieces[i * (parts - 1) + part - 1];
      j->lane = l;
      j->block = &block;
      j->leased = true;
      req->jobs.push_back(j);
      j->request = req;
      j->priority = priority;
      j->next = nullptr;
      j->result = {};
      j->io = {};
      j->fence = {};
      j->profile = {};
      j->profile.foreign_count = l->foreign;
      j->io.queued = Now();
      auto offset = bytes * part;
      j->block_id = d.block_id;
      j->buffer_ref = s.ref;
      j->buffer_offset = s.offset + offset;
      j->bytes = std::min(bytes, d.bytes - offset);
      j->block_offset = offset;
      if (chunked || !l->serial_reads || i == 0) l->Enqueue(j);
    }
  }
  l->wake.notify_one();
  return req;
}

extern "C" Request* cascadekv_lane_restore(int parts, Lane* l, Queue* q,
                                           const Input* items, int n,
                                           const int64_t* map, int64_t len) {
  return Begin(parts, l, q, items, n, map, len);
}

// Fatal NVMe poll errors leave no poller to signal queued restore requests.
// Never admit more requests after this call. CUDA jobs already issued retire
// through their normal events.
extern "C" void cascadekv_lane_abort(Lane* l) {
  Lock lock(l->mu);
  auto fail = [&](Job* j) {
    auto* r = j->request;
    if (l->serial_reads && r->ablation) {
      while (r->remaining > 1)
        l->Complete(r->jobs[r->jobs.size() - r->remaining + 1], -EIO);
    }
    l->Complete(j, -EIO);
  };
  while (l->first) {
    Job* j = l->first;
    l->first = j->next;
    fail(j);
  }
  l->last = nullptr;
  for (auto* j : l->outstanding) fail(j);
  l->outstanding.clear();
#ifdef CKV_URING
  l->mla_waiters = 0;
#endif
}

// Resolve alignment and cached prefix once, before leasing slots.
extern "C" Request* cascadekv_lane_split(int parts, Lane* l, Queue* q,
                                         Input* items, int n,
                                         const int64_t* map, int64_t len,
                                         uint64_t unit, uint64_t capacity,
                                         uint64_t cached) {
  if (!l || !q || !items || !unit || !capacity || n < 1) return nullptr;
  for (int i = 0; i < n; ++i) {
    auto& d = items[i];
    if (!d.bytes || d.bytes > capacity) return nullptr;
    const auto pad = (unit - d.bytes % unit) % unit;
    d.bytes += std::min(capacity - d.bytes, pad);
    d.skip = cached > d.start ? std::min(d.tokens, cached - d.start) : 0;
  }
  return Begin(parts, l, q, items, n, map, len);
}

extern "C" int cascadekv_lane_peak_reads(Lane* l) {
  Lock guard(l->mu);
  return l->peak;
}

// Only the restore thread waits here. The shared NVMe owner continues to
// service writes and other requests while peer ranks finish their reads.
static int WaitForCPU(Lock& guard, Request* r) {
  r->done.wait(guard, [&] { return r->remaining == 0; });
  for (auto* j : r->jobs)
    if (j->result.status) return j->result.status;
  return 0;
}

extern "C" int cascadekv_lane_wait_cpu(Lane* l, Request* r) {
  Lock guard(l->mu);
  return WaitForCPU(guard, r);
}

// Accumulate across windows. The hot path never materializes per-piece
// result objects, but validation applies even when tracing is off.
extern "C" int cascadekv_lane_finish(Lane* l, Request* r, Row* rows,
                                     FenceTiming* timing, Profile* profiles,
                                     Summary* total, int cancel) {
  const auto entered = Now();
  Lock guard(l->mu);
  int status = 0;
  if (r->ablation) {
    status = WaitForCPU(guard, r);
    if (cancel && !status) status = -ECANCELED;
    if (!status) {
      r->remaining = static_cast<int>(r->jobs.size());
      auto* q = r->queue;
      guard.unlock();
      {
        Lock lock(q->mu);
        for (auto* j : r->jobs) {
          j->result.queued = Now();
          q->pending.Push(j);
        }
      }
      q->ready.notify_all();
      guard.lock();
    }
  }
  r->done.wait(guard, [&] { return r->remaining == 0; });
  const auto awake = Now();
  for (auto* j : r->jobs) {
    const auto& io = j->io;
    const auto& gpu = j->result;
    if (!status) status = gpu.status;
    if (!status && !(io.start > 0 && io.start <= io.ready &&
                     io.ready <= gpu.start && gpu.start <= gpu.completed))
      status = -EPROTO;
    if (total) {
      if (!total->first_read || io.start < total->first_read)
        total->first_read = io.start;
      total->io_end = std::max(total->io_end, io.ready);
      if (!total->gpu_start || gpu.start < total->gpu_start)
        total->gpu_start = gpu.start;
      total->gpu_end = std::max(total->gpu_end, gpu.completed);
      total->copies += gpu.copies;
      total->batches += gpu.copies > 0;
      total->bytes += j->bytes;
    }
    if (rows) {
      j->io.gpu = gpu;
      *rows++ = io;
    }
    if (timing) *timing++ = j->fence;
    if (profiles) {
      *profiles = j->profile;
      profiles->notified = r->notified;
      profiles->entered = entered;
      profiles->awake = awake;
      ++profiles;
    }
    j->leased = false;
    if (j->slot >= 0) l->free.push_back(j->slot);
  }
  r->jobs.clear();
  r->next = l->recycled;
  l->recycled = r;
  if (profiles) profiles[-1].collected = Now();
  return status;
}

extern "C" void cascadekv_lane_kick(Lane* l) {
  Lock guard(l->mu);
  l->interrupt = true;
  l->wake.notify_one();
}

extern "C" int cascadekv_lane_busy(Lane* l) {
  Lock guard(l->mu);
  return l->first != nullptr || !l->outstanding.empty();
}

const std::vector<ckv::Ticket>& completed_reads(const Lane* lane) {
  return lane->completed;
}

// Called only by the single NVMe queue owner, never by a second poller.
// Pass through writes and non-fused reads in dequeue order.
// Bound the time away from the scheduler even under continuous reads.
extern "C" int cascadekv_lane_drive(Lane* l, ckv_result* other, int idle,
                                    WritePressure pressure) {
  if (!l || !other) return -EINVAL;
  Lock guard(l->mu);
  auto& inflight = l->outstanding;
  l->completed.clear();
  auto finish_read = [&](Job* j, int error) {
    if (!error) {
      j->io.ready = Now();
      // Completion order can differ from chunk order. The queue owner
      // hands the last successful completion to metadata outside l->mu.
      auto& block = *j->block;
      if (block.ticket.lease && !--block.pending)
        l->completed.push_back(block.ticket);
    }
    if (error || j->request->ablation) {
      auto* r = j->request;
      if (r->ablation && l->serial_reads && r->remaining > 1)
        l->Enqueue(r->jobs[r->jobs.size() - r->remaining + 1]);
      l->Complete(j, error);
      return;
    }
    auto* q = j->request->queue;
    guard.unlock();
    {
      Lock queue_lock(q->mu);
      j->result.queued = Now();
      q->pending.PushReady(j);
    }
    q->ready.notify_one();
    guard.lock();
  };
  // Only a quiescent owner can stay in native code between requests.
  // A write, release, reclaimer or close always kicks this condition.
  const bool parked = idle == 2;
  const auto until = Now() + (parked ? 20000000 : 0);
  for (;;) {
    if (idle && !l->first && inflight.empty()) {
      l->wake.wait_for(guard, std::chrono::microseconds(parked ? 20000 : 500),
                       [&] { return l->first || l->interrupt; });
    }
    const bool kicked = l->interrupt;
    l->interrupt = false;
    if (idle && !l->first && inflight.empty()) return 0;

    const auto deadline = parked ? until : Now() + (idle ? 1000000 : 50000);
    ckv_result results[CKV_IO_BURST];
    int forwarded = 0;
    do {
      while (l->first && !l->Blocked()) {
        Job* j = l->first;
        if (!j->io.active) j->io.active = Now();
        j->io.start = Now();
        if (!j->block_id) {
          l->first = j->next;
          if (!l->first) l->last = nullptr;
          j->io.submitted = j->io.burst = j->io.observed = j->io.start;
          finish_read(j, 0);
          continue;
        }
        int rc = ckv_read(l->client, j->block_id, j->buffer_ref,
                          j->buffer_offset, j->block_offset, j->bytes, &j->rid);
        if (rc == -ENOSPC || rc == -EAGAIN) {
          ++j->profile.retries;
          break;
        }
        j->profile.mixed = !idle;
        j->profile.poll_start_gap =
            l->last_poll > j->io.queued ? l->last_poll - j->io.queued : 0;
        l->first = j->next;
        if (!l->first) l->last = nullptr;
        j->io.submitted = Now();
        if (rc)
          finish_read(j, rc);
        else {
#ifdef CKV_URING
          if (j->rid & CKV_MLA_WAITER) ++l->mla_waiters;
          if (j->priority && l->budget) {
            j->credit = j->bytes;
            l->used += j->credit;
          }
#endif
          inflight.push_back(j);
          l->peak = std::max(l->peak, static_cast<int>(inflight.size()));
        }
      }
      if (idle && inflight.empty() && !l->first) return 0;
#ifdef CKV_URING
      // Park only when there are no other operations for the poller to
      // service. A fence, foreign work or shutdown interrupts this wait.
      if (idle && !kicked && inflight.empty() && l->Blocked()) {
        l->wake.wait_until(guard,
                           std::chrono::steady_clock::time_point(
                               std::chrono::nanoseconds(deadline)),
                           [&] { return !l->Blocked() || l->interrupt; });
        if (l->interrupt) return 0;
        continue;
      }
#endif
      guard.unlock();
      int n = ckv_poll(l->client, results, CKV_IO_BURST, pressure);
      const auto burst = Now();
      guard.lock();
      if (n < 0) return n;
      l->last_poll = burst;
      for (int i = 0; i < n; i++) {
        const auto& row = results[i];
        auto it = std::find_if(inflight.begin(), inflight.end(), [&](Job* j) {
          return row.request_id == j->rid;
        });
        if (it == inflight.end()) {
          ++l->foreign;
          other[forwarded++] = row;
          continue;
        }
        Job* j = *it;
        *it = inflight.back();
        inflight.pop_back();
#ifdef CKV_URING
        if (j->rid & CKV_MLA_WAITER) --l->mla_waiters;
#endif
        j->profile.foreign_count = l->foreign - j->profile.foreign_count;
        j->io.joined = row.joined;
        j->io.burst = burst;
        j->io.observed = Now();
        finish_read(j, row.status
                           ? row.status
                           : (row.completed_bytes != j->bytes ? -EIO : 0));
      }
      if (!l->completed.empty()) return forwarded;
      if (forwarded || kicked || l->interrupt ||
          (idle && !l->first && inflight.empty()))
        break;
    } while (Now() < deadline);
    // Always propagate unexpected foreign completions to the owner's
    // existing validation. Never overwrite them on the next parked poll.
    if (forwarded || !parked || kicked || l->interrupt || Now() >= until)
      return forwarded;
  }
}

Queue* device::start_queue(const Transfer& transfer, int id, int batch,
                           int depth, const uint64_t* streams,
                           const uint64_t* scratch) {
  auto owner = std::make_unique<Queue>();
  auto* q = owner.get();
  q->transfer = transfer;
  q->device = id;
  q->batch = batch;
  q->depth = depth;
  for (int i = 0; i < kStreams; ++i) {
    auto stream = reinterpret_cast<device::Stream>(streams[i]);
    if (q->depth > 1) q->waiters[i] = std::thread(&Queue::Retire, q, i, stream);
    q->workers[i] =
        std::thread(&Queue::Work, q, i, stream,
                    scratch ? reinterpret_cast<void*>(scratch[i]) : nullptr);
  }
  return owner.release();
}

extern "C" void cascadekv_queue_destroy(Queue* q) {
  delete q;
}

extern "C" void cascadekv_mla_queue_destroy(Queue* q) {
  cascadekv_queue_destroy(q);
}

}  // namespace cascadekv
