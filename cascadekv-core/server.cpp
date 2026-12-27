// SPDX-License-Identifier: Apache-2.0
// Single writer for a node-local pool. KVCache transfers stay in workers.
#include "wire.h"
#ifdef CKV_URING
#include "uring/file_blob.h"
#endif
#include "snapshot.h"
#include "ckv/flight.h"
#include "ckv/profile.h"
#include "ckv/slots.h"
#include <poll.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <unistd.h>
#include <signal.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <thread>
#include <cstdio>
#include <system_error>
#include <list>
#include <unordered_map>
#include <unordered_set>
namespace {
using namespace ckv;
volatile sig_atomic_t stopping = 0;
void stop(int) {
  stopping = 1;
}
struct Peer {
  std::string engine;
  int rank = -2;
  bool completions = false;
  // Unallocated lookups are cancellable. Allocated reads are protected
  // until the workers acknowledge them, even if a scheduler goes away.
};
struct Entry {
  std::string key, writer;
  uint64_t version = 0, complete = 0;
  unsigned disk_readers = 0;
  bool keep_stage = false;
  uint64_t flight = 0;
  uint32_t stage = 0;
};
struct Lease {
  std::string engine;
  Ticket ticket;
  uint64_t disk_left, host_left;
};
void require(bool cond, const char* msg) {
  if (!cond) throw std::runtime_error(msg);
}
class Directory {
  Profile cfg;
  std::string layout, model, window_piece;
  std::unordered_set<std::string> joined;
  uint64_t epoch, mask, writers, version = 0, serial = 0;
  std::vector<Entry> slots;
  std::vector<uint32_t> free_windows, free_stages;
  std::unique_ptr<SharedTable> publication;
  uint32_t stage_slots = 0;
#ifdef CKV_URING
  uint64_t split_free = 0, page_private = 0;
#endif
  // Independent of the LRU slot allocator. Extent IDs are one-based
  // handles for data blobs. Replicated MLA has a single extent.
  std::vector<uint64_t> free_extents, scratch;
  void restore_mapping(const std::vector<IndexRow>& rows) {
    const auto count = cfg.extent_count();
    std::vector<bool> used(count);
#ifdef CKV_URING
    if (cfg.pages() && cfg.staging_total) {
      const auto count_split = std::count_if(rows.begin(), rows.end(),
          [&](const IndexRow& row) { return cfg.shared_read(row.extents.at(0)); });
      auto plan = file::split_plan(cfg, count_split);
      split_free = plan.windows;
      page_private = plan.private_bytes;
    }
#endif
    for (const auto& row : rows) {
      for (auto id : row.extents) {
#ifdef CKV_URING
        id = cfg.physical(id);
#endif
        if (!id || id > count || used[id - 1])
          throw std::runtime_error("invalid or duplicate SSD extent");
        used[id - 1] = true;
      }
      publication->map(row.slot, row.version, row.extents);
    }
    free_extents.reserve(count);
    for (uint64_t id = 1; id <= count; ++id)
      if (!used[id - 1]) free_extents.push_back(id);
  }
  void assign(uint32_t slot, uint64_t version) {
    scratch.clear();
    for (uint32_t shard = 0; shard < cfg.disk_shards(); ++shard) {
      if (free_extents.empty())
        throw std::logic_error("SSD extent pool exhausted");
#ifdef CKV_URING
      scratch.push_back(cfg.tagged(free_extents.back()));
#else
      scratch.push_back(free_extents.back());
#endif
      free_extents.pop_back();
    }
    publication->map(slot, version, scratch);
  }
  void release_mapping(uint32_t slot) {
    publication->copy(slot, scratch);
#ifdef CKV_URING
    if (cfg.pages())
      for (auto& ref : scratch) ref = cfg.physical(ref);
#endif
    free_extents.insert(free_extents.end(), scratch.begin(), scratch.end());
    publication->unmap(slot);
  }
  // Host slots can outlive their SSD mapping. Keep pin counts and queue
  // positions by physical host slot, not by reusable disk index.
  struct HostSlot {
    unsigned readers = 0;
    std::list<uint32_t>::iterator position;
  };
  std::vector<HostSlot> stages;
  std::vector<unsigned> window_readers;
  std::list<uint32_t> reclaimable;
  void detach_stage(Entry& e) {
    if (!e.stage) return;
    auto& host = stages[e.stage];
    if (!host.readers) {
      if (e.keep_stage) reclaimable.erase(host.position);
      free_stages.push_back(e.stage);
    }
    // A detached reader returns the host slot on its final H2D ack.
    e.keep_stage = false;
    e.stage = 0;
  }
  void recycle_stage(uint32_t id) {
    auto& e = slots[id];
    if (!e.stage || e.complete != writers || stages[e.stage].readers) return;
    if (e.keep_stage)
      stages[e.stage].position = reclaimable.insert(reclaimable.end(), id);
    else
      detach_stage(e);
  }
  uint32_t read_slot(uint64_t flight) const {
#ifdef CKV_URING
    if (cfg.mla_slots) return Profile::mla_slot(flight);
#endif
    return window_index(flight);
  }
  Ticket pin(Peer& peer, uint32_t id) {
    auto& e = slots[id];
    if (e.stage) {
      auto& host = stages[e.stage];
      if (!host.readers && e.keep_stage) reclaimable.erase(host.position);
      ++host.readers;
    } else {
      if (!e.disk_readers && !e.flight && !free_windows.empty()) {
#ifdef CKV_URING
        if (cfg.mla_slots) {
          require(serial + 1 < (1ull << 46), "MLA lease generation exhausted");
          e.flight = ((serial + 1) << 16) | free_windows.back();
        } else
#endif
          e.flight = flight_id(serial + 1, free_windows.back());
        free_windows.pop_back();
      }
      ++e.disk_readers;
      if (e.flight) ++window_readers[read_slot(e.flight)];
    }
    pool.touch(id);
    Ticket t{e.version, ++serial, id, e.stage, e.flight};
    leases.emplace(serial, Lease{peer.engine, t, e.stage ? 0 : mask,
                                 e.stage || e.flight ? mask : 0});
    return t;
  }
  void acknowledge(const Peer& peer, Ticket t, uint64_t bits, bool disk_only) {
    auto it = leases.find(t.lease);
    if (it == leases.end()) return;
    auto& l = it->second;
    const auto& key = l.ticket;
    require(l.engine == peer.engine && key.slot == t.slot &&
                key.generation == t.generation,
            "invalid lease");
    auto& e = slots[key.slot];
    if (l.disk_left && !(l.disk_left &= ~bits)) {
      require(e.version == key.generation && e.disk_readers, "invalid SSD pin");
      --e.disk_readers;
#ifdef CKV_URING
      // For shared reads the worker defers its disk ack through the H2D
      // fence. No rank may recycle or clear a sibling's source early.
      if (!e.disk_readers && !key.flight && cfg.shared_reads()) {
        auto ref = publication->resolve(key.slot, key.generation, 0);
        if (cfg.shared_read(ref)) {
          device->release_split(ref);
          if (cfg.pages() && cfg.staging_total) ++split_free;
        }
      }
#endif
    }
    if (!disk_only && l.host_left && !(l.host_left &= ~bits)) {
      if (key.stage && !--stages[key.stage].readers) {
        if (e.version == key.generation)
          recycle_stage(key.slot);
        else
          free_stages.push_back(key.stage);
      }
      if (key.flight && !--window_readers[read_slot(key.flight)]) {
        free_windows.push_back(read_slot(key.flight));
        if (e.version == key.generation) e.flight = 0;
      }
    }
    if (!l.disk_left && !l.host_left) leases.erase(it);
  }
  std::unordered_map<std::string, unsigned> keys;
  std::unordered_map<uint64_t, Lease> leases;
  std::unique_ptr<SnapshotDevice> device;
  std::unique_ptr<Snapshot> snapshot;
  Slots pool;

  // Guarded by pool.mutex. A covered slot appears in a committed or
  // in-progress snapshot. Its blobs must survive a crash
  // until a newer committed image no longer names the slot.
  std::vector<bool> covered;
  std::vector<uint32_t> held;
#ifdef CKV_URING
  // A released mapping must disappear from both durable generations.
  std::vector<uint32_t> previous_retirements;
  bool pressure = false;
#endif
  std::condition_variable_any wake;
  bool dirty = false, closing = false;
  std::thread checkpointer;
  std::exception_ptr failed;
  bool defer(uint32_t id) {
    if (!covered[id]) return false;
    covered[id] = false;
    held.push_back(id);
#ifdef CKV_URING
    if (held.size() >= std::max(1u, (cfg.capacity - Slots::target(cfg.capacity))/2)) {
      pressure = true;
      wake.notify_one();
    }
#endif
    dirty = true;
    return true;
  }
  void checkpoint_loop() {
    using namespace std::chrono;
    try {
#ifdef CKV_URING
      cpu_set_t cpus;
      CPU_ZERO(&cpus);
      CPU_SET(cfg.snapshot_core,&cpus);
      if (sched_setaffinity(0,sizeof(cpus),&cpus))
        throw std::system_error(errno,std::generic_category(),"pin file checkpointer");
#endif
      const auto period = milliseconds(cfg.snapshot_interval_ms);
      auto next = steady_clock::now() + period;
      std::vector<IndexRow> rows;
      for (;;) {
        // Concurrent RPCs can update read pins, lease state and the LRU.
        // Only this thread touches checkpoint bookkeeping in shared mode.
        std::shared_lock lock(pool.mutex);
#ifdef CKV_URING
        wake.wait_until(lock, next, [&] { return closing || pressure; });
        if (pressure) next = steady_clock::now();
        pressure = false;
#else
        wake.wait_until(lock, next, [&] { return closing; });
#endif
        if (closing && !dirty) return;
        auto start = steady_clock::now();
        next += period;
        if (next <= start) next = start + period;
        if (!dirty) continue;
        // Traverse contiguous slots and reuse the previous copy's key storage.
        rows.resize(keys.size());
        size_t n = 0;
        for (uint32_t id = 0; id < slots.size(); ++id) {
          const auto& e = slots[id];
          if (e.complete != writers || e.key.empty()) continue;
          auto& row = rows[n++];
          row.slot = id;
          row.version = e.version;
          row.key = e.key;
          publication->copy(id, row.extents);
          covered[id] = true;
        }
        rows.resize(n);
        // Evictions during the write belong to the *next* checkpoint.
        std::vector<uint32_t> retiring;
        retiring.swap(held);
        dirty = false;
        lock.unlock();
        auto copied = steady_clock::now();
        snapshot->save(rows);
        auto end = steady_clock::now();
        std::fprintf(stderr,
                     "CascadeKV snapshot blocks=%zu retired=%zu capture_us=%ld "
                     "total_us=%ld\n",
                     rows.size(), retiring.size(),
                     duration_cast<microseconds>(copied - start).count(),
                     duration_cast<microseconds>(end - start).count());
#ifdef CKV_URING
        std::unique_lock write(pool.mutex);
        retiring.swap(previous_retirements);
        if (!previous_retirements.empty()) {
          dirty = true;
          // Advance one more generation even with an idle index.
          pressure = true;
        }
#else
        if (retiring.empty()) continue;
        std::unique_lock write(pool.mutex);
#endif
        for (auto id : retiring) {
          release_mapping(id);
          pool.release(id);
        }
      }
    } catch (...) {
      std::unique_lock lock(pool.mutex);
      failed = std::current_exception();
      std::fprintf(stderr,
                   "CascadeKV snapshot failed, stopping index updates\n");
    }
  }
  void shutdown() {
    pool.stop();
    if (checkpointer.joinable()) {
      {
        std::lock_guard lock(pool.mutex);
        closing = true;
      }
      wake.notify_one();
      checkpointer.join();
    }
  }
  void recover(const std::string& fingerprint) {
    auto prefix = pack({"ckv-v1", fingerprint});
    auto start = std::chrono::steady_clock::now();
    auto next = std::make_unique<Snapshot>(*device, cfg.capacity, cfg.disk_shards(),
                                           prefix + cfg.storage_identity());
    auto rows = next->load(prefix + layout);
    // Reject a mismatched client without poisoning future joins. Once we
    // start publishing mappings a failed recovery requires a clean restart.
    try {
      snapshot = std::move(next);
      restore_mapping(rows);
      covered.resize(cfg.capacity);
      std::vector<uint32_t> live;
      for (auto& row : rows) {
        keys.emplace(row.key, row.slot);
        slots[row.slot] = {std::move(row.key), {}, row.version, writers};
        version = std::max(version, row.version);
        live.push_back(row.slot);
        covered[row.slot] = true;
      }
      pool.recover(live);
      auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - start)
                    .count();
      std::fprintf(stderr,
                   "CascadeKV recovered %zu committed blocks in %ld us\n",
                   live.size(), us);
      std::fprintf(stderr, "CascadeKV Block Table snapshot interval=%u ms\n",
                   cfg.snapshot_interval_ms);
      model = fingerprint;
      checkpointer = std::thread(&Directory::checkpoint_loop, this);
    } catch (...) {
      failed = std::current_exception();
      throw;
    }
  }
  Ticket reserve(const std::string& engine, const std::string& key) {
    if (keys.count(key)) return {};
    auto slot = pool.take();
    if (slot < 0) return {};
    auto i = uint32_t(slot);
    keys[key] = i;
    slots[i] = {key, engine, ++version};
    assign(i, version);
    if (free_stages.empty() && !reclaimable.empty())
      detach_stage(slots[reclaimable.front()]);
    if (!free_stages.empty()) {
      slots[i].stage = free_stages.back();
      free_stages.pop_back();
    }
    return {version, 0, i, slots[i].stage};
  }

 public:
  explicit Directory(Profile p)
      : cfg(std::move(p)),
        layout(cfg.identity()),
        mask(UINT64_MAX >> (64 - cfg.ranks)),
        writers(cfg.shards() == 1 ? 1 : mask),
        slots(cfg.capacity),
        pool(cfg.capacity) {
    pool.setup(
        [this](uint32_t id) {
          auto& e = slots[id];
          if (e.complete != writers || e.disk_readers) return false;
          detach_stage(e);
          if (!e.key.empty()) keys.erase(e.key);
          e = {};
          return true;
        },
        [this](uint32_t id) {
          if (defer(id)) return true;
          release_mapping(id);
          return false;
        });
    if (cfg.replicated)
      for (uint32_t i = 0; i < window_count(cfg.capacity, cfg.block_bytes); ++i)
        free_windows.push_back(i);
#ifdef CKV_URING
    if (cfg.mla_slots) {
      for (uint32_t i = 0; i < cfg.mla_slots; ++i) free_windows.push_back(i);
      std::fprintf(stderr, "CascadeKV MLA read pool slots=%u bytes=%lu\n",
                   cfg.mla_slots, cfg.mla_bytes());
    }
#endif
    if (getrandom(&epoch, sizeof(epoch), 0) != sizeof(epoch))
      throw std::runtime_error("pool id failed");
    auto name = "shared-" + std::to_string(epoch);
    device = open_snapshot_device(cfg, name);
#ifdef CKV_URING
    if (!cfg.calibration_input.empty() && cfg.load_pool_calibration()) {
      cfg.calibration_input.clear();
      layout = cfg.identity();
      std::fprintf(stderr, "CascadeKV calibrated new pool chunk_bytes=%lu\n",
                   cfg.chunk_bytes());
    } else if (cfg.calibrated_pool) {
      std::fprintf(stderr, "CascadeKV reused pool calibration chunk_bytes=%lu\n",
                   cfg.chunk_bytes());
    } else if (cfg.paper_chunk_bytes) {
      std::fprintf(stderr, "CascadeKV using offline calibration, skipping probe, "
                           "chunk_bytes=%lu\n", cfg.chunk_bytes());
    } else {
      std::fprintf(stderr, "CascadeKV %s, using fallback chunk_bytes=%lu\n",
                   cfg.calibration_input.empty() ? "automatic calibration disabled" :
                                                   "existing pool without calibration",
                   cfg.chunk_bytes());
    }
#endif
    auto shards = cfg.shards();
#ifdef CKV_URING
    stage_slots = cfg.write_slots();
#else
    stage_slots = stage_count(cfg.capacity, cfg.block_bytes, shards);
#endif
    publication =
        std::make_unique<SharedTable>(stage_slots, shards, cfg.capacity, -1,
                                      cfg.disk_shards());
    stages.resize(stage_slots + 1);
    window_readers.resize(free_windows.size());
    for (auto i = stage_slots; i; --i) free_stages.push_back(i);
  }
  int share(int socket) const { return publication->share(socket); }
  // Drain short bursts without another poll or per-message heap allocation.
  // Leave a bound on work per rank so a busy sender cannot starve lookups.
  bool drain(const Peer& peer, int fd) {
    struct Packet {
      char op;
      char body[max_keys * sizeof(Ticket)];
    } packet;
    for (int i = 0; i < 16; ++i) {
      auto n = recv(fd, &packet, sizeof(packet), MSG_DONTWAIT | MSG_TRUNC);
      if (n < 0) return errno == EAGAIN || errno == EINTR;
      if (n == 1 && packet.op == Flush) {
        if (send(fd, &packet.op, 1, MSG_DONTWAIT | MSG_NOSIGNAL) != 1)
          return false;
        continue;
      }
      if (n <= 1 || size_t(n) > sizeof(packet) || (n - 1) % sizeof(Ticket) ||
          (packet.op != ReadDone && packet.op != Release))
        return false;
      std::shared_lock lock(pool.mutex);
      if (failed) return false;
      const uint64_t bit = uint64_t{1} << peer.rank;
      for (size_t pos = 0; pos < size_t(n - 1); pos += sizeof(Ticket)) {
        Ticket t;
        std::memcpy(&t, packet.body + pos, sizeof(t));
        acknowledge(peer, t, bit, packet.op == ReadDone);
      }
    }
    return true;
  }
  ~Directory() { shutdown(); }
  void finish() {
    shutdown();
    if (failed) std::rethrow_exception(failed);
  }
  std::vector<Ticket> dispatch(Peer& peer, uint32_t op,
                               const std::string& body) {
    // Only serve() mutates leases, read pins and LRU order in shared mode.
    // The checkpoint reads committed keys/extents only. The recycler and
    // all changes to mappings or committed generations take exclusive access.
    std::unique_lock write(pool.mutex, std::defer_lock);
    std::shared_lock read(pool.mutex, std::defer_lock);
    if (op == Lookup || op == Release || op == Cancel || op == Evictions)
      read.lock();
    else
      write.lock();
    if (failed) std::rethrow_exception(failed);
    std::vector<Ticket> response;
    if (op == Join) {
      require(peer.rank == -2 && body.size() > layout.size() &&
                  body.compare(body.size() - layout.size(), layout.size(),
                               layout) == 0,
              "incompatible storage");
      auto fields = unpack(body.substr(0, body.size() - layout.size()));
      // A fixed-layout client would address another extent.
      require(fields.size() == 5 && fields[4] == protocol,
              "incompatible metadata client");
      int rank = std::stoi(fields[2]);
      require(rank >= -1 && rank < int(cfg.ranks), "invalid rank");
      if (model.empty()) recover(fields[1]);
      require(model == fields[1], "model or KVCache layout mismatch");
      // All readers of a shared host slot must agree on the intervals
      // covered by its completion flags. Disk layout is independent of this.
      if (cfg.replicated && rank >= 0) {
        if (window_piece.empty()) window_piece = fields[3];
        require(window_piece == fields[3], "inconsistent MLA read boundaries");
      }
      // Each vLLM engine ID is unique. Never let a second process
      // acknowledge a crashed rank's outstanding reads or writes.
      require(joined.insert(fields[0] + "/" + std::to_string(rank)).second,
              "duplicate engine rank");
      peer = {fields[0], rank};
      Ticket response{epoch, 0, 0, stage_slots};
#ifdef CKV_URING
      // Join has no read lease. Return the page budget after recovery.
      response.lease = page_private;
#endif
      return {response};
    }
    require(peer.rank != -2, "registration required");
    if (op == Evictions) return {{pool.evictions.load()}};
    if (op == Reserve || op == Lookup) {
      require(peer.rank == -1, "scheduler only");
      auto blocks = unpack(body);
      for (auto& key : blocks) {
        if (op == Reserve) {
          response.push_back(reserve(peer.engine, key));
          continue;
        }
        auto it = keys.find(key);
        if (it == keys.end()) break;
        auto& e = slots[it->second];
        // A lookup never waits for D2H. All shards must be visible in
        // the same generation, or the prefix ends here.
#ifdef CKV_URING
        if (cfg.single_mla() && e.complete != writers) break;
        // A bounded pool must not grow on a burst. Existing readers
        // can still join a live slot. Return the longest usable prefix.
        if (cfg.staging_total && cfg.mla_slots && !e.stage && !e.flight &&
            free_windows.empty()) break;
#endif
        if (e.stage) {
          if (!publication->staged(e.stage, e.version)) break;
        } else if (e.complete != writers)
          break;
#ifdef CKV_URING
        if (cfg.pages() && cfg.staging_total && !e.stage && !e.disk_readers &&
            cfg.shared_read(publication->resolve(it->second, e.version, 0))) {
          if (!split_free) break;
          --split_free;
        }
#endif
        response.push_back(pin(peer, it->second));
      }
      return response;
    }
    auto bits = peer.rank < 0 ? mask : (uint64_t{1} << peer.rank);
    auto tickets = decode(body);
    for (auto t : tickets) {
      require(t.slot < slots.size(), "invalid slot");
      if (op != Commit) {
        require((op == Release && peer.rank >= 0) ||
                    (op == Cancel && peer.rank == -1),
                "invalid read acknowledgement");
        acknowledge(peer, t, bits, false);
        continue;
      }
      auto& e = slots[t.slot];
      require(t.generation && e.version == t.generation, "stale generation");
      require(peer.rank >= 0 && (writers & bits) && e.writer == peer.engine &&
                  !t.lease,
              "invalid writer");
      if (e.complete & bits) continue;
      e.complete |= bits;
      if (e.complete == writers) {
        dirty = true;
        // A scheduler can return its published host slot for further
        // reads. Private writes and unstaged shards use SSD as usual.
        e.keep_stage = t.stage && t.stage == e.stage &&
                       publication->staged(e.stage, e.version);
        recycle_stage(t.slot);
      }
    }
    return response;
  }
};
int serve(Profile config, const std::string& path) {
  auto addr = address(path);
  Directory directory(std::move(config));
  int server = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
  umask(0077);
  if (server < 0 ||
      bind(server, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0)
    throw std::system_error(errno, std::generic_category(),
                            "bind metadata socket");
  struct Cleanup {
    const std::string& path;
    ~Cleanup() { unlink(path.c_str()); }
  } cleanup{path};
  if (listen(server, 128)) throw std::runtime_error("listen failed");
  signal(SIGTERM, stop);
  signal(SIGINT, stop);
  std::unordered_map<int, Peer> peers;
  std::array<char, max_packet> packet;
  fprintf(stderr, "CascadeKV metadata ready at %s\n", path.c_str());
  std::vector<pollfd> fds;
  while (!stopping) {
    fds.clear();
    fds.push_back({server, POLLIN, 0});
    for (auto& p : peers) fds.push_back({p.first, POLLIN, 0});
    int n = poll(fds.data(), fds.size(), 250);
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) throw std::runtime_error("poll failed");
    if (!n) continue;
    if (fds[0].revents & POLLIN) {
      int fd = accept4(server, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
      if (fd >= 0) {
        ucred cred{};
        socklen_t len = sizeof(cred);
        if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &len) ||
            cred.uid != geteuid())
          close(fd);
        else
          peers.emplace(fd, Peer{});
      }
    }
    for (size_t i = 1; i < fds.size(); ++i) {
      if (!fds[i].revents) continue;
      int fd = fds[i].fd;
      auto& peer = peers.at(fd);
      if (peer.completions) {
        try {
          if (directory.drain(peer, fd)) continue;
        } catch (const std::exception& ex) {
          std::fprintf(stderr, "ckv-meta: completion rejected: %s\n",
                       ex.what());
        }
        close(fd);
        peers.erase(fd);
        continue;
      }
      auto bytes = recv(fd, packet.data(), packet.size(), MSG_TRUNC);
      if (bytes < 0 &&
          (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK))
        continue;
      if (bytes > 0 && bytes <= ssize_t(packet.size())) {
        std::string reply;
        try {
          reply = std::string(1, 0) +
                  encode(directory.dispatch(
                      peer, packet[0], {packet.data() + 1, size_t(bytes - 1)}));
        } catch (const std::exception& ex) {
          reply = std::string(1, 1) + ex.what();
        }
        if (send(fd, reply.data(), reply.size(), MSG_NOSIGNAL) ==
            ssize_t(reply.size())) {
          if (packet[0] != Join || reply[0] || peer.rank < 0) continue;
          // The new endpoint inherits the authenticated worker identity.
          int events = directory.share(fd);
          if (events >= 0) {
            peers.emplace(events, Peer{peer.engine, peer.rank, true});
            continue;
          }
        }
      }
      // Fail closed. Unacknowledged generations stay quarantined rather
      // than reusing an LBA while a disconnected peer may still write it.
      close(fd);
      peers.erase(fd);
    }
  }
  for (auto& p : peers) close(p.first);
  close(server);
  directory.finish();
  return 0;
}
}  // namespace
int main(int argc, char** argv) try {
#ifdef CKV_URING
  const bool probe = argc == 4 && std::string(argv[1]) == "--auto-calibrate";
  if (argc != 3 && !probe)
    throw std::invalid_argument(
        "usage: ckv-meta [--auto-calibrate] io.json /absolute/path/to/socket");
  const char* path = argv[argc - 2];
  auto cfg = ckv::Profile::load(path);
#ifdef CKV_HAS_CALIBRATOR
  // Explicit --auto-calibrate also respects complete offline measurements.
  if (!cfg.paper_chunk_bytes && (probe || cfg.auto_calibrate))
    cfg.calibration_input = path;
#else
  if (probe)
    throw std::invalid_argument("automatic calibration requires a CUDA io_uring build");
#endif
#else
  const bool fresh =
      argc == 4 && std::string(argv[1]) == "--recreate-blobstore";
  if (argc != 3 && !fresh)
    throw std::invalid_argument(
        "usage: ckv-meta [--recreate-blobstore] io.json "
        "/absolute/path/to/socket");
  auto cfg = ckv::Profile::load(argv[argc - 2]);
  cfg.recreate_blobstore = fresh;
#endif
  return serve(std::move(cfg), argv[argc - 1]);
} catch (const std::exception& e) {
  fprintf(stderr, "ckv-meta: %s\n", e.what());
  return 1;
}
