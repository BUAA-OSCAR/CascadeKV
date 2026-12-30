// SPDX-License-Identifier: Apache-2.0
#include "ckv/io.h"
#include "ckv/flight.h"
#include "ckv/profile.h"
#include "ckv/shard.h"

#include <spdk/env.h>
#include <spdk/nvme.h>
#include "claims.h"
#include "ckv/snapshot.h"
#include "blob.h"
#include "member.h"
#ifdef CKV_POOL_OFFLINE
#include "offline.h"
#include "format_guard.h"
#endif
#include <sys/mman.h>
#include <linux/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <list>
#include <memory>
#include <stdexcept>
#include <thread>

namespace ckv::nvme {
struct Drive {
  spdk_nvme_ctrlr* ctrl = nullptr;
  spdk_nvme_ns* ns = nullptr;
  spdk_nvme_qpair *read = nullptr, *write = nullptr;
  uint32_t sector = 0, limit = 0;
  uint64_t start = 0;
  bool checked = false;
  uint32_t arbitration = 0;
  void check_weights() {
    // Controller initialization can succeed even if Set Features failed.
    auto confirm = [](void* ctx, const spdk_nvme_cpl* cpl) {
      auto& d = *static_cast<Drive*>(ctx);
      if (!spdk_nvme_cpl_is_error(cpl)) d.arbitration = cpl->cdw0;
      d.checked = true;
    };
    if (spdk_nvme_ctrlr_cmd_get_feature(ctrl, SPDK_NVME_FEAT_ARBITRATION, 0,
                                        nullptr, 0, confirm, this))
      throw std::runtime_error("cannot query NVMe arbitration");
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!checked) {
      if (spdk_nvme_ctrlr_process_admin_completions(ctrl) < 0 ||
          std::chrono::steady_clock::now() > deadline)
        throw std::runtime_error("NVMe arbitration query failed");
    }
    // Weights in the NVMe arbitration feature are zero-based.
    if ((arbitration & 0xffffff07u) != 0x07000001u)
      throw std::runtime_error("controller did not apply 8:1 WRR");
  }
};
struct Cmd {
  uint64_t id, logical, left, bytes;
  char* data;
  bool write;
  uint32_t pending = 0;
  int error = 0;
  ckv::ReadFence* fence = nullptr;
  uint64_t flight = 0;
  bool joined = false;
  uint64_t wait_start = 0;
};
}  // namespace ckv::nvme

namespace {
constexpr size_t huge = ckv::staging_page;
void complete(void* ctx, const spdk_nvme_cpl* result) {
  auto& cmd = *static_cast<ckv::nvme::Cmd*>(ctx);
  if (spdk_nvme_cpl_is_error(result)) cmd.error = -EIO;
  --cmd.pending;
}
struct Affinity {
  cpu_set_t saved;
  Affinity() {
    if (sched_getaffinity(0, sizeof(saved), &saved))
      throw std::runtime_error("cannot read original affinity");
  }
  ~Affinity() { sched_setaffinity(0, sizeof(saved), &saved); }
};
}  // namespace

struct ckv_io final : ckv::BlobDisk {
  using Cmd = ckv::nvme::Cmd;
  using Drive = ckv::nvme::Drive;
  std::unique_ptr<ckv::BlobPool> blobs;
  ckv::SPDKStorageAddress* addresses = nullptr;
  static constexpr auto address_zone = "ckv-blob-map-v1";
  ckv::Profile cfg;
  int rank;
  bool initialized = false;
  uint64_t seq = 0;
  std::atomic<uint64_t> read_bytes{0};
  // Created once under the SPDK startup lock, mapped by all workers.
  static constexpr auto zone = "ckv-shared-reads";
  static constexpr auto writes = "ckv-write-staging";
  char* write_base = nullptr;
  size_t write_bytes = 0;
  char* map_zone(const char* name, size_t len) {
    void* mem =
        spdk_process_is_primary()
            ? spdk_memzone_reserve_aligned(name, len, SPDK_ENV_NUMA_ID_ANY,
                                           SPDK_MEMZONE_NO_IOVA_CONTIG, 4096)
            : spdk_memzone_lookup(name);
    if (!mem) throw std::runtime_error("cannot map shared staging");
    return static_cast<char*>(mem);
  }
  char* shared = nullptr;
  size_t shared_bytes = 0;
  ckv::ReadFence* fences = nullptr;
  uint64_t piece = 0;
  // Primary publishes this count after recovering the writer TP tags,
  // before the first worker is allowed to join the pool.
  uint64_t* split_count() {
    return reinterpret_cast<uint64_t*>(addresses + cfg.extent_count());
  }
  void init_shared(uint32_t count) {
    shared_bytes = cfg.disk_bytes() * count;
    piece = cfg.chunk_bytes();
    const auto positions = ckv::ReadFence::index(shared_bytes);
    auto len = shared_bytes + sizeof(ckv::ReadFence) * positions;
    shared = map_zone(zone, len);
    fences = reinterpret_cast<ckv::ReadFence*>(shared + shared_bytes);
    if (spdk_process_is_primary())
      std::fill_n(fences, positions, ckv::ReadFence{});
  }
  void* base = nullptr;
  size_t size = 0, mapped = 0;
  std::unique_ptr<ckv::Claim> core, peers;
  ckv::Claims claims;
  std::vector<Drive> drives;
  std::list<Cmd> active;
  // One credit per worker read.
  // NVMe stripes, passive waiters and metadata I/O do not consume credits.
  uint32_t active_reads = 0;
  std::vector<spdk_pci_addr> allowed;
  bool failed = false;
  int index(const spdk_nvme_transport_id* id) const {
    if (id->trtype != SPDK_NVME_TRANSPORT_PCIE) return -1;
    auto it = std::find(cfg.devices.begin(), cfg.devices.end(), id->traddr);
    return it == cfg.devices.end() ? -1 : int(it - cfg.devices.begin());
  }
  static bool probe(void* ctx, const spdk_nvme_transport_id* id,
                    spdk_nvme_ctrlr_opts* opts) {
    auto& self = *static_cast<ckv_io*>(ctx);
    if (self.index(id) < 0) return false;
    if (self.cfg.priority) {
      opts->arb_mechanism = SPDK_NVME_CC_AMS_WRR;
      opts->arbitration_burst = 1;
      opts->high_priority_weight = 7;
      opts->medium_priority_weight = opts->low_priority_weight = 0;
    }
    return true;
  }
  static void attach(void* ctx, const spdk_nvme_transport_id* id,
                     spdk_nvme_ctrlr* ctrl, const spdk_nvme_ctrlr_opts*) {
    auto& self = *static_cast<ckv_io*>(ctx);
    int i = self.index(id);
    if (i >= 0) self.drives[i].ctrl = ctrl;
  }
  uint64_t capacity(size_t i) const {
    return spdk_nvme_ns_get_size(drives.at(i).ns);
  }
  std::string serial(size_t i) const {
    auto* data = spdk_nvme_ctrlr_get_data(drives.at(i).ctrl);
    return {reinterpret_cast<const char*>(data->sn), sizeof(data->sn)};
  }
  void member_io(bool write, size_t i, uint64_t pos, void* data, size_t bytes) {
    auto& d = drives.at(i);
    auto size = spdk_nvme_ns_get_size(d.ns);
    if (pos > size || bytes > size - pos || pos % d.sector || bytes % d.sector)
      throw std::runtime_error("invalid namespace access");
    auto* q = write ? d.write : d.read;
    auto fn = write ? spdk_nvme_ns_cmd_write : spdk_nvme_ns_cmd_read;
    while (bytes) {
      auto n = std::min<size_t>(d.limit, bytes);
      Cmd cmd{};
      cmd.pending = 1;
      if (fn(d.ns, q, data, pos / d.sector, n / d.sector, complete, &cmd,
             write ? SPDK_NVME_IO_FLAGS_FORCE_UNIT_ACCESS : 0))
        throw std::runtime_error("member I/O submission failed");
      while (cmd.pending) {
        if (spdk_nvme_qpair_process_completions(q, 0) < 0) {
          release_qpairs();
          throw std::runtime_error("member queue failed");
        }
      }
      if (cmd.error) throw std::runtime_error("member I/O failed");
      pos += n;
      bytes -= n;
      data = static_cast<char*>(data) + n;
    }
  }
  template <bool media_only = false>
  void init(const ckv::Profile& profile, int worker, const char* pool,
            bool offline = false) {
    // Raw creation must go through OfflinePool's exclusive signature checks.
    if (!media_only && profile.formatting())
      throw std::invalid_argument("Blobstore creation requires offline pool tools");
    cfg = profile;
    const bool metadata = worker < 0;
    if (!pool || std::strncmp(pool, "shared-", 7))
      throw std::invalid_argument("NVMe access requires ckv-meta");
    rank = worker;
    const auto cpu =
        std::to_string(metadata ? cfg.snapshot_core : cfg.cores[rank]);
    ckv::Claim boot("boot-" + std::to_string(geteuid()));
    boot.wait();
    core = std::make_unique<ckv::Claim>("core-" + cpu);
    core->exclusive();
    claims.acquire(cfg, pool, metadata);
    allowed.resize(cfg.devices.size());
    drives.resize(cfg.devices.size());
    for (size_t i = 0; i < cfg.devices.size(); ++i) {
      const auto& addr = cfg.devices[i];
      if (spdk_pci_addr_parse(&allowed[i], addr.c_str()))
        throw std::invalid_argument(addr);
    }
    Affinity save;
    spdk_env_opts opts{};
    opts.opts_size = sizeof(opts);
    spdk_env_opts_init(&opts);
    auto list = "[" + cpu + "]";
    opts.name = "cascade";
    opts.core_mask = list.c_str();
    opts.shm_id = cfg.shm_id;
    opts.pci_allowed = allowed.data();
    opts.num_pci_addr = allowed.size();
    if (spdk_env_init(&opts) < 0)
      throw std::runtime_error("SPDK initialization failed");
    initialized = true;
    peers = std::make_unique<ckv::Claim>("secondaries-" +
                                         std::to_string(cfg.shm_id));
    if (spdk_process_is_primary() != metadata)
      throw std::runtime_error("SPDK snapshots require ckv-meta as primary");
    if (!spdk_process_is_primary()) peers->shared();
    if (spdk_nvme_probe(nullptr, this, probe, attach, nullptr))
      throw std::runtime_error("NVMe probe failed");
    write_bytes = cfg.write_bytes();
    if (!media_only && !offline && write_bytes)
      write_base = map_zone(writes, write_bytes);
    uint64_t smallest = UINT64_MAX;
    for (auto& d : drives) {
      if (!d.ctrl || !(d.ns = spdk_nvme_ctrlr_get_ns(d.ctrl, 1)) ||
          !spdk_nvme_ns_is_active(d.ns))
        throw std::runtime_error("no active namespace 1");
      smallest = std::min<uint64_t>(smallest, spdk_nvme_ns_get_size(d.ns));
    }

    for (auto& d : drives) {
      d.sector = spdk_nvme_ns_get_sector_size(d.ns);
      d.limit = std::min<uint32_t>(spdk_nvme_ns_get_max_io_xfer_size(d.ns),
                                   ckv::stripe);
      d.start = cfg.offset_bytes;
      auto size = spdk_nvme_ns_get_size(d.ns);
      if (!d.sector || 4096 % d.sector || d.limit < 4096 ||
          d.limit % d.sector || spdk_nvme_ns_get_md_size(d.ns) ||
          d.start > size || size < ckv::member::prefix)
        throw std::runtime_error(
            "incompatible NVMe range, sector size or metadata");
      auto mode = spdk_nvme_ctrlr_get_regs_cc(d.ctrl).bits.ams;
      if (mode != (cfg.priority ? SPDK_NVME_CC_AMS_WRR : SPDK_NVME_CC_AMS_RR))
        throw std::runtime_error(
            "controller arbitration does not match requested mode");
      if (cfg.priority && spdk_process_is_primary()) d.check_weights();
      spdk_nvme_io_qpair_opts q{};
      spdk_nvme_ctrlr_get_default_io_qpair_opts(d.ctrl, &q, sizeof(q));
      q.qprio = cfg.priority ? SPDK_NVME_QPRIO_HIGH : SPDK_NVME_QPRIO_URGENT;
      d.read = spdk_nvme_ctrlr_alloc_io_qpair(d.ctrl, &q, sizeof(q));
      if (cfg.priority) {
        q.qprio = SPDK_NVME_QPRIO_LOW;
        d.write = spdk_nvme_ctrlr_alloc_io_qpair(d.ctrl, &q, sizeof(q));
      } else
        d.write = d.read;
      if (!d.read || !d.write)
        throw std::runtime_error("cannot allocate NVMe queues");
    }
    std::unique_ptr<void, decltype(&spdk_dma_free)> buf(
        spdk_dma_malloc(4096, 4096, nullptr), spdk_dma_free);
    if (!buf) throw std::bad_alloc();
    const auto origin = ckv::member::resolve(cfg, *this, buf.get());
    if (cfg.member_uuid == ckv::catalog::UUID{})
      ckv::member::size_store(cfg, smallest);
    for (size_t i = 0; i < drives.size(); ++i) {
      auto& d = drives[i];
      d.start = origin;
      const auto end = ckv::member::limit(capacity(i));
      if (origin >= end || ckv::member::length(cfg, i) > end - origin)
        throw std::runtime_error("store exceeds namespace");
    }
    // The offline tool supplies its own BlobDisk to isolate metadata writes.
    if constexpr (media_only) return;
    addresses = reinterpret_cast<ckv::SPDKStorageAddress*>(
        map_zone(address_zone,
                 cfg.extent_count() * sizeof(*addresses) + sizeof(uint64_t)));
    if (spdk_process_is_primary()) {
      blobs = ckv::BlobPool::open(cfg, *this, addresses);
      // Offline calibration never admits secondaries.
      if (!offline) claims.publish(cfg, pool);
      read_bytes.store(0);
    }
    if (!offline && cfg.staging.read_windows)
      init_shared(cfg.staging.read_windows);
    if (!metadata && cfg.staging.needs_split_plan()) {
      auto n = __atomic_load_n(split_count(), __ATOMIC_ACQUIRE);
      if (n) init_shared(n);
    }
    fprintf(stderr, "CascadeKV NVMe %s rank %d, %zu SSDs, %s\n",
            spdk_process_is_primary() ? "primary" : "secondary", rank,
            drives.size(), cfg.priority ? "WRR 8:1" : "RR");
  }
  // Blobstore device callbacks run only on the primary during startup,
  // checkpointing and shutdown. The ordinary worker poll loop is separate.
  void submit(bool write, uint64_t logical, void* data, size_t bytes,
              void* token) override {
    active.push_back({uintptr_t(token), logical, bytes, bytes,
                      static_cast<char*>(data), write});
    if (!failed) issue(active.back());
  }
  void release_qpairs() {
    for (auto& d : drives) {
      if (d.write && d.write != d.read) spdk_nvme_ctrlr_free_io_qpair(d.write);
      if (d.read) spdk_nvme_ctrlr_free_io_qpair(d.read);
      d.read = d.write = nullptr;
    }
  }
  void poll_disk() override {
    ckv_result out[64];
    auto n = failed ? -EIO : poll(out, 64);
    if (n < 0) {
      // Abort device commands before returning their buffers to Blobstore.
      // Fail callbacks instead of unwinding through close/unload.
      failed = true;
      release_qpairs();
      std::list<Cmd> aborted;
      aborted.swap(active);
      for (auto& cmd : aborted)
        ckv::BlobPool::complete(reinterpret_cast<void*>(cmd.id), n);
      return;
    }
    for (int i = 0; i < n; ++i)
      ckv::BlobPool::complete(reinterpret_cast<void*>(out[i].request_id),
                              out[i].status);
  }
  void issue(Cmd& c) {
    auto before = c.left;
    while (!c.error && c.left) {
      auto a = ckv::locate(c.logical, c.left, drives.size());
      auto& d = drives[a.device];
      uint32_t len = std::min(d.limit, a.length);
      auto fn = c.write ? spdk_nvme_ns_cmd_write : spdk_nvme_ns_cmd_read;
      int rc = fn(d.ns, c.write ? d.write : d.read, c.data,
                  (d.start + a.offset) / d.sector, len / d.sector, complete, &c,
                  c.write ? SPDK_NVME_IO_FLAGS_FORCE_UNIT_ACCESS : 0);
      if (rc == -ENOMEM || rc == -EAGAIN) break;
      if (rc) {
        c.error = rc;
        break;
      }
      ++c.pending;
      c.data += len;
      c.logical += len;
      c.left -= len;
    }
    if (!c.write && before != c.left)
      read_bytes.fetch_add(before - c.left, std::memory_order_relaxed);
  }
  int submit(bool write, uint64_t block, uint64_t region, uint64_t offset,
             uint64_t pos, uint64_t bytes, uint64_t* id) {
    // The calibration primary addresses untagged physical blobs directly.
    ckv::PageRange range{pos, bytes, 0};
    using Sharing = ckv::KVLayout::Sharing;
    auto sharing = Sharing::Private;
    if (rank >= 0) {
      if (auto rc = ckv::check_shard_access(cfg, rank, block, write)) return rc;
      sharing = cfg.sharing(block);
      range = ckv::shard_range(cfg, rank, block, pos, bytes);
      block = cfg.physical(block);
    }
    bool staging = write && region == CKV_WRITE_REGION;
    bool pooled = region != 1 && !staging;
    size_t limit = staging ? write_bytes : pooled ? shared_bytes : size;
    if (staging && !ckv::valid_staged_write(cfg, rank, offset, pos, bytes))
      return -EINVAL;
    if (!base || !block || block > cfg.extent_count() || !id || !bytes ||
        ((pos | offset | bytes) & 4095) || offset >= limit ||
        bytes > limit - offset || pos >= cfg.block_bytes ||
        bytes > cfg.block_bytes - pos)
      return -EINVAL;
    if (!pooled && sharing == Sharing::Split) return -EINVAL;
    const uint64_t slot = ckv::window_index(region);
    if (pooled) {
      const auto window = slot * cfg.disk_bytes();
      if (!shared || write || sharing == Sharing::Private || region < 256 ||
          !piece || offset != window + range.source + pos || pos % piece ||
          bytes != std::min(piece, cfg.block_bytes - pos) ||
          window + range.offset + range.length > shared_bytes)
        return -EINVAL;
      offset = window + range.offset;
    }
    if (failed) return -EIO;
    if (seq >= CKV_SHARED_WAITER - 1) return -EOVERFLOW;
    if (active.size() >= CKV_MAX_INFLIGHT) return -EAGAIN;
    if (!write && rank >= 0 && active_reads >= cfg.read_qd) return -EAGAIN;
    const auto start = addresses[block - 1].logical;
    active.push_back({++seq, start + range.offset, range.length, bytes,
                      (staging  ? write_base
                       : pooled ? shared
                                : static_cast<char*>(base)) +
                          offset,
                      write});
    *id = seq;
    auto& c = active.back();
    if (pooled) {
      c.flight = region;
      c.fence = &fences[ckv::ReadFence::index(offset)];
      if (!c.fence->claim(region)) {
        c.joined = true;
        *id = c.id |= CKV_SHARED_WAITER;
        c.wait_start = spdk_get_ticks();
        return 0;
      }
    }
    if (!write && rank >= 0) ++active_reads;
    issue(c);
    return 0;
  }
  int poll(ckv_result* results, uint32_t max) {
    if (active.empty()) return 0;
    for (auto& d : drives) {
      if (spdk_nvme_qpair_process_completions(d.read, 0) < 0) failed = true;
      if (d.read != d.write &&
          spdk_nvme_qpair_process_completions(d.write, 0) < 0)
        failed = true;
    }
    if (failed) {
      for (auto& c : active)
        if (c.fence && !c.joined) c.fence->finish(c.flight, -EIO);
      return -EIO;
    }
    unsigned n = 0;
    for (auto it = active.begin(); it != active.end() && n < max;) {
      if (it->joined) {
        int status = it->fence->result(it->flight);
        const auto elapsed = spdk_get_ticks() - it->wait_start;
        if (status == -EAGAIN && elapsed < 30 * spdk_get_ticks_hz()) {
          ++it;
          continue;
        }
        it->error = status == -EAGAIN ? -ETIMEDOUT : status;
        it->left = 0;
      }
      if (!it->joined) issue(*it);
      if (it->pending || (!it->error && it->left)) {
        ++it;
        continue;
      }
      if (it->fence && !it->joined) it->fence->finish(it->flight, it->error);
      results[n++] = {it->id, it->error, it->error ? 0 : it->bytes, it->joined};
      if (!it->joined && !it->write && rank >= 0) --active_reads;
      it = active.erase(it);
    }
    // A full qpair recovers as its outstanding commands complete. With
    // no commands in flight there is no completion to free resources.
    if (!n && !active.empty() &&
        std::none_of(active.begin(), active.end(),
                     [](auto& c) { return c.pending || c.joined; }))
      return -ENOMEM;
    return int(n);
  }
  ~ckv_io() {
    // vLLM stops TP workers concurrently. Keep the primary and its admin
    // queues alive while the secondaries release their I/O queues.
    if (peers && spdk_process_is_primary()) {
      auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
      while (!peers->try_exclusive()) {
        if (std::chrono::steady_clock::now() >= end) {
          std::fprintf(
              stderr,
              "CascadeKV secondary still active during primary shutdown\n");
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    blobs.reset();
    if (addresses && spdk_process_is_primary()) spdk_memzone_free(address_zone);
    release_qpairs();
    spdk_nvme_detach_ctx* detach = nullptr;
    for (auto& d : drives) {
      if (d.ctrl && spdk_nvme_detach_async(d.ctrl, &detach))
        std::fprintf(stderr, "CascadeKV NVMe detach failed\n");
    }
    if (detach) spdk_nvme_detach_poll(detach);
    if (base) {
      spdk_mem_unregister(base, mapped);
      if (munmap(base, mapped)) std::perror("CascadeKV munmap");
    }
    if (write_base && spdk_process_is_primary()) spdk_memzone_free(writes);
    if (shared && spdk_process_is_primary()) spdk_memzone_free(zone);
    if (initialized) spdk_env_fini();
  }
};

namespace ckv {
void with_calibration_pool(
    const Profile& cfg, const std::function<void(ckv_io_t*, BlobPool&)>& probe) {
  ckv_io io;
  auto id = "shared-offline-" + std::to_string(getpid());
  io.init(cfg, -1, id.c_str(), true);
  try {
    probe(&io, *io.blobs);
  } catch (...) {
    // Abort in-flight DMA before checkpoint cleanup polls this queue.
    // Calibration IDs are integers, not Blobstore callback pointers.
    if (!io.active.empty()) {
      io.failed = true;
      io.release_qpairs();
      io.active.clear();
    }
    throw;
  }
}
namespace {
// ckv-meta owns the SPDK primary for the lifetime of the pool.
// Only recovery and the single checkpoint thread use this private qpair.
class NvmeSnapshot final : public SnapshotDevice {
  ckv_io io;

 public:
  NvmeSnapshot(Profile& cfg, const std::string& pool) {
    io.init(cfg, -1, pool.c_str());
    cfg.store_gib = io.cfg.store_gib;
    snapshot_tag = io.blobs->snapshot_tag;
  }
  void prepare_splits(uint32_t count) override {
    if (count) io.init_shared(count);
    __atomic_store_n(io.split_count(), uint64_t(count), __ATOMIC_RELEASE);
  }
  uint64_t persistent_id(uint64_t ref) const override {
    return checked_extent(io.cfg.extent_count(), ref);
  }
  uint64_t runtime_id(uint64_t id) const override {
    return checked_extent(io.cfg.extent_count(), id);
  }
  void transfer(bool write, uint64_t offset, void* data,
                size_t bytes) override {
    io.blobs->checkpoint(write, offset, data, bytes);
  }
};
}  // namespace
#ifdef CKV_POOL_OFFLINE
std::unique_ptr<OfflineMedia> open_media(Profile& cfg) {
  struct NvmeMedia final : OfflineMedia {
    ckv_io io;
    explicit NvmeMedia(const Profile& cfg) {
      auto name = "shared-transfer-" + std::to_string(getpid());
      io.init<true>(cfg, -1, name.c_str());
    }
    uint64_t capacity(size_t i) const override {
      return spdk_nvme_ns_get_size(io.drives.at(i).ns);
    }
    std::string serial(size_t i) const override { return io.serial(i); }
    void member_io(bool write, size_t i, uint64_t pos, void* data, size_t n) override {
      io.member_io(write, i, pos, data, n);
    }
    void check_members(void* buffer) override {
      auto* p = static_cast<unsigned char*>(buffer);
      for (size_t i = 0; i < io.drives.size(); ++i) {
        auto& d = io.drives[i];
        if (io.cfg.discard &&
            !(spdk_nvme_ns_get_flags(d.ns) & SPDK_NVME_NS_DEALLOCATE_SUPPORTED))
          throw std::runtime_error("NVMe deallocate is unsupported");
        member_io(false, i, 0, buffer, stripe);
        if (std::memcmp(p, &member::signature, sizeof(member::signature)))
          check_signatures(p);
        if (!std::memcmp(p, "SPDKBLOB", 8))
          throw std::runtime_error("unregistered SPDK Blobstore");
        if (i) {
          member_io(false, i, d.start, buffer, stripe);
          check_signatures(p);
          if (!std::memcmp(p, "SPDKBLOB", 8))
            throw std::runtime_error("unexpected SPDK header on secondary member");
        }
        member_io(false, i, capacity(i) - stripe, buffer, stripe);
        if (!std::memcmp(p + stripe - d.sector, "EFI PART", 8))
          throw std::runtime_error("backup GPT: refusing mkfs");
        // Linux MD 1.0 and 0.90 place their superblock near the end.
        // The last page belongs to CascadeKV on an initialized namespace.
        const auto tail = member::mirror(capacity(i)) - (capacity(i) - stripe);
        for (size_t off = 0; off < stripe; off += 512) {
          if (off >= tail && off < tail + sizeof(member::Page) &&
              !std::memcmp(p + tail, &member::signature, sizeof(member::signature)))
            continue;
          if (!std::memcmp(p + off, "\xfc\x4e\x2b\xa9", 4))
            throw std::runtime_error("RAID signature: refusing mkfs");
        }
      }
    }
    void discard_range() override {
      for (size_t i = 0; i < io.drives.size(); ++i) {
        auto& d = io.drives[i];
        // The final stripe group need not be full. Never round up every drive.
        uint64_t left = member::length(io.cfg, i) / d.sector;
        spdk_nvme_dsm_range range{};
        range.starting_lba = d.start / d.sector;
        while (left) {
          range.length = std::min<uint64_t>(left, (256u << 20) / d.sector);
          nvme::Cmd cmd{};
          cmd.pending = 1;
          if (spdk_nvme_ns_cmd_dataset_management(
                  d.ns, d.write, SPDK_NVME_DSM_ATTR_DEALLOCATE, &range, 1,
                  complete, &cmd))
            throw std::runtime_error("NVMe discard submission failed");
          while (cmd.pending) {
            if (spdk_nvme_qpair_process_completions(d.write, 0) < 0) {
              io.release_qpairs();
              throw std::runtime_error("NVMe discard queue failed");
            }
          }
          if (cmd.error) throw std::runtime_error("NVMe discard failed");
          range.starting_lba += range.length;
          left -= range.length;
        }
      }
    }
    void transfer(bool write, uint64_t off, void* data, size_t n) override {
      if (io.failed) throw std::runtime_error("offline qpair failed");
      io.submit(write, off, data, n, this);
      ckv_result r{};
      int done;
      do {
        done = io.poll(&r, 1);
      } while (!done);
      if (done < 0) {
        io.failed = true;
        io.release_qpairs();
        io.active.clear();
      }
      if (done != 1 || r.status || r.completed_bytes != n)
        throw std::runtime_error("offline NVMe transfer failed");
    }
  };
  auto media = std::make_unique<NvmeMedia>(cfg);
  cfg.store_gib = media->io.cfg.store_gib;
  cfg.member_uuid = media->io.cfg.member_uuid;
  return media;
}
#endif

std::unique_ptr<SnapshotDevice> open_snapshot_device(Profile& cfg,
                                                     const std::string& pool) {
  return std::make_unique<NvmeSnapshot>(cfg, pool);
}
}  // namespace ckv

extern "C" int ckv_open(const char* path, uint32_t rank, uint32_t ranks,
                        const char* pool, ckv_io_t** out) {
  try {
    auto p = std::make_unique<ckv_io>();
    auto cfg = ckv::Profile::load(path);
    if (cfg.ranks != ranks || rank >= ranks)
      throw std::invalid_argument("TP size does not match storage profile");
    p->init(cfg, rank, pool);
    *out = p.release();
    return 0;
  } catch (const std::exception& ex) {
    fprintf(stderr, "CascadeKV NVMe: %s\n", ex.what());
    return -EIO;
  }
}
extern "C" uint64_t ckv_read_bytes(ckv_io_t* c) {
  return c->read_bytes.load(std::memory_order_relaxed);
}
extern "C" int ckv_maintain(ckv_io_t* c) {
  for (auto& d : c->drives)
    if (spdk_nvme_ctrlr_process_admin_completions(d.ctrl) < 0) return -EIO;
  return 0;
}
extern "C" void ckv_close(ckv_io_t* c) {
  delete c;
}
extern "C" int ckv_get_layout(ckv_io_t* c, ckv_layout* m) {
  *m = {c->cfg.block_bytes,
        4096,
        c->cfg.block_bytes * c->cfg.capacity,
        c->cfg.cores[c->rank],
        c->shared,
        c->shared_bytes,
        c->cfg.chunk_bytes(),
        c->write_base,
        c->write_bytes,
        c->cfg.read_qd};
  return 0;
}
extern "C" int ckv_alloc(ckv_io_t* c, uint64_t bytes, void** host,
                         uint64_t* region) {
  if (c->base || !bytes || bytes > SIZE_MAX - huge) return -EINVAL;
  c->mapped = (bytes + huge - 1) & ~(huge - 1);
  void* p = mmap(
      nullptr, c->mapped, PROT_READ | PROT_WRITE,
      MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB | MAP_POPULATE,
      -1, 0);
  if (p == MAP_FAILED) return -errno;
  if (spdk_mem_register(p, c->mapped) != 0) {
    munmap(p, c->mapped);
    return -EFAULT;
  }
  c->size = bytes;
  *host = c->base = p;
  *region = 1;
  return 0;
}
extern "C" int ckv_free(ckv_io_t* c, uint64_t region) {
  if (region != 1 || !c->base || !c->active.empty()) return -EBUSY;
  if (spdk_mem_unregister(c->base, c->mapped)) return -EFAULT;
  int rc = munmap(c->base, c->mapped);
  c->base = nullptr;
  return rc ? -errno : 0;
}
extern "C" int ckv_read(ckv_io_t* c, uintptr_t b, uint64_t r, uint64_t off,
                        uint64_t pos, uint64_t n, uint64_t* id) {
  return c->submit(false, b, r, off, pos, n, id);
}
extern "C" int ckv_write(ckv_io_t* c, uintptr_t b, uint64_t r, uint64_t off,
                         uint64_t pos, uint64_t n, uint64_t* id) {
  return c->submit(true, b, r, off, pos, n, id);
}
extern "C" int ckv_poll(ckv_io_t* c, ckv_result* r, uint32_t n, WritePressure) {
  return c->poll(r, n);
}
