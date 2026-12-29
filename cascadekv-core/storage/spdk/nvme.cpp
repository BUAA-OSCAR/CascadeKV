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
#ifdef CKV_POOL_OFFLINE
#include "offline.h"
#include "format_guard.h"
#endif
#include "../calibration.h"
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
#include <optional>
#include <stdexcept>
#include <thread>

namespace ckv {
void calibrate(Profile&, ckv_io_t*, BlobPool&, const SPDKStorageAddress*,
               const calibration::Plan&);
}

namespace {
constexpr size_t huge = ckv::staging_page;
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
void complete(void* ctx, const spdk_nvme_cpl* result) {
  auto& cmd = *static_cast<Cmd*>(ctx);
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
  std::unique_ptr<ckv::BlobPool> blobs;
  ckv::SPDKStorageAddress* addresses = nullptr;
  static constexpr auto address_zone = "ckv-blob-map-v1";
  ckv::Profile cfg;
  int rank;
  bool initialized = false;
  uint64_t seq = 0;
  std::atomic<uint64_t> read_bytes{0};
  // Created once under the SPDK startup lock, mapped by all workers.
  static constexpr auto zone = "ckv-mla-reads";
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
  uint64_t piece = 0, fence_stride = 0;
  // Primary publishes this count after recovering the writer TP tags,
  // before the first worker is allowed to join the pool.
  uint64_t* split_count() {
    return reinterpret_cast<uint64_t*>(addresses + cfg.extent_count());
  }
  void init_shared(uint32_t count) {
    shared_bytes = cfg.disk_bytes() * count;
    piece = cfg.chunk_bytes();
    // Every non-tail piece spans at least one stripe. Keep the shared
    // layout independent of any particular engine's calibrated size.
    fence_stride = cfg.pages() ? cfg.disk_bytes() / 4096
                               : ckv::fence_count(cfg.block_bytes);
    auto len = shared_bytes + sizeof(ckv::ReadFence) * count * fence_stride;
    shared = map_zone(zone, len);
    fences = reinterpret_cast<ckv::ReadFence*>(shared + shared_bytes);
    if (spdk_process_is_primary())
      std::fill_n(fences, count * fence_stride, ckv::ReadFence{});
  }
  void* base = nullptr;
  size_t size = 0, mapped = 0;
  std::unique_ptr<ckv::Claim> core, peers;
  ckv::Claims claims;
  std::vector<Drive> drives;
  std::list<Cmd> active;
  // One credit per worker read, including a waiter promoted by poll().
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
  template <bool media_only = false>
  void init(const ckv::Profile& profile, int worker, const char* pool,
            const ckv::calibration::Options* offline = nullptr) {
    cfg = profile;
    const bool metadata = worker < 0;
    std::optional<ckv::calibration::Plan> plan;
    if (metadata && (offline || !cfg.calibration_file.empty())) {
#ifdef CKV_CUDA_CALIBRATION
      plan.emplace(ckv::stripe, cfg.devices.size(), cfg.block_bytes, cfg.read_qd,
                   offline ? *offline : ckv::calibration::Options{});
#else
      throw std::runtime_error("automatic calibration requires CUDA");
#endif
    }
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
    ckv::size_named_store(cfg, smallest);
    const auto needed = ckv::BlobPool::size(cfg);
    for (auto& d : drives) {
      d.sector = spdk_nvme_ns_get_sector_size(d.ns);
      d.limit = std::min<uint32_t>(spdk_nvme_ns_get_max_io_xfer_size(d.ns),
                                   ckv::stripe);
      auto per_disk =
          ((needed - 1) / ckv::stripe / drives.size() + 1) * ckv::stripe;
      d.start = cfg.offset_bytes;
      auto size = spdk_nvme_ns_get_size(d.ns);
      if (!d.sector || 4096 % d.sector || d.limit < 4096 ||
          d.limit % d.sector || spdk_nvme_ns_get_md_size(d.ns) ||
          d.start > size || per_disk > size - d.start)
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
    // The offline tool supplies its own BlobDisk to isolate metadata writes.
    if constexpr (media_only) return;
    addresses = reinterpret_cast<ckv::SPDKStorageAddress*>(
        map_zone(address_zone,
                 cfg.extent_count() * sizeof(*addresses) + sizeof(uint64_t)));
    if (spdk_process_is_primary()) {
      blobs = ckv::BlobPool::open(cfg, *this, addresses);
#ifdef CKV_CUDA_CALIBRATION
      if (plan) {
        std::fprintf(stderr, "CascadeKV starting %s SPDK calibration on GPU %d\n",
                     offline ? "offline" : "automatic", offline ? offline->gpu : 0);
        try {
          ckv::calibrate(cfg, this, *blobs, addresses, *plan);
          if (!offline) ckv::save_calibration(cfg);
        } catch (...) {
          // Calibration IDs are integers, not Blobstore callback pointers.
          // Abort in-flight DMA before checkpoint cleanup can poll this queue.
          if (!active.empty()) {
            failed = true;
            release_qpairs();
            active.clear();
          }
          throw;
        }
      }
#endif
      // Automatic calibration can change chunk_bytes(), part of identity().
      // Offline calibration never admits secondaries.
      if (!offline) claims.publish(cfg, pool);
      read_bytes.store(0);
    }
    if (!offline && cfg.primary_only()) init_shared(cfg.staging.mla_slots);
    if (!metadata && cfg.pages()) {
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
    const bool page = cfg.pages() && rank >= 0;
    const auto writer = page ? cfg.writer_tp(block) : cfg.shards();
    if (page) {
      if (!ckv::Profile::page_tp(writer) || (write && writer != cfg.ranks))
        return -EINVAL;
      block = cfg.physical(block);
    }
    bool staging = write && region == CKV_WRITE_REGION;
    bool pooled = region != 1 && !staging;
    size_t limit = staging ? write_bytes : pooled ? shared_bytes : size;
    if (staging &&
        (pos || bytes != cfg.block_bytes || offset % bytes ||
         (!cfg.primary_only() && offset / bytes % cfg.ranks != uint64_t(rank))))
      return -EINVAL;
    if (!base || !block || block > cfg.extent_count() || !id || !bytes ||
        ((pos | offset | bytes) & 4095) || offset >= limit ||
        bytes > limit - offset || pos >= cfg.block_bytes ||
        bytes > cfg.block_bytes - pos)
      return -EINVAL;
    const auto range = page ? ckv::page_range(cfg.block_bytes, cfg.ranks, rank,
                                              writer, pos, bytes)
                            : ckv::PageRange{pos, bytes, 0};
    if (page && pooled != (writer < cfg.ranks)) return -EINVAL;
    const uint64_t slot = ckv::window_index(region);
    if (pooled) {
      const auto window = slot * cfg.disk_bytes();
      if (!shared || write || region < 256 || !piece ||
          offset != window + range.source + pos || pos % piece ||
          bytes != std::min(piece, cfg.block_bytes - pos) ||
          window + range.offset + range.length > shared_bytes)
        return -EINVAL;
      offset = window + range.offset;
    }
    if (failed) return -EIO;
    if (seq >= CKV_MLA_WAITER - 1) return -EOVERFLOW;
    if (active.size() >= CKV_MAX_INFLIGHT) return -EAGAIN;
    const bool peer = pooled && rank >= 0 &&
                      ckv::shared_read_owner(block, writer, cfg.ranks, rank) !=
                          uint32_t(rank);
    if (!write && rank >= 0 && !peer && active_reads >= cfg.read_qd)
      return -EAGAIN;
    // Only a confirmed empty pool permits primary scratch writes.
    if (cfg.primary_only() && write && rank > 0) return -EPERM;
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
      // All readers of a shared window use the same chunk boundaries.
      const auto flag = page ? range.offset / 4096 : pos / piece;
      c.fence = &fences[slot * fence_stride + flag];
      if (peer || !c.fence->claim(region)) {
        c.joined = true;
        *id = c.id |= CKV_MLA_WAITER;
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
        // A designated reader can arrive late or process blocks in a
        // different order. After 100 ms take over only an unclaimed piece.
        if (status == -ESTALE) {
          if (elapsed < spdk_get_ticks_hz() / 10 ||
              active_reads >= cfg.read_qd) {
            ++it;
            continue;
          }
          if (it->fence->claim(it->flight)) {
            it->joined = false;
            ++active_reads;
          } else {
            status = it->fence->result(it->flight);
          }
        }
        if (it->joined) {
          if (status == -EAGAIN && elapsed < 30 * spdk_get_ticks_hz()) {
            ++it;
            continue;
          }
          it->error = status == -EAGAIN ? -ETIMEDOUT : status;
          it->left = 0;
        }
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
#ifdef CKV_CUDA_CALIBRATION
void offline_probe(Profile& cfg, const calibration::Options& opts) {
  // No shared engine, worker staging or service socket during this run.
  ckv_io io;
  auto id = "shared-offline-" + std::to_string(getpid());
  io.init(cfg, -1, id.c_str(), &opts);
  cfg.sizing = io.cfg.sizing;
}
#endif
namespace {
// ckv-meta owns the SPDK primary for the lifetime of the pool.
// Only recovery and the single checkpoint thread use this private qpair.
class NvmeSnapshot final : public SnapshotDevice {
  ckv_io io;

 public:
  NvmeSnapshot(Profile& cfg, const std::string& pool) {
    io.init(cfg, -1, pool.c_str());
    cfg.sizing = io.cfg.sizing;
    cfg.store_gib = io.cfg.store_gib;
    snapshot_tag = io.blobs->snapshot_tag;
  }
  void prepare_splits(uint32_t count) override {
    if (count) io.init_shared(count);
    __atomic_store_n(io.split_count(), uint64_t(count), __ATOMIC_RELEASE);
  }
  uint64_t persistent_id(uint64_t ref) const override {
    return SPDKStorageMap(io.cfg, io.addresses).persistent_id(ref);
  }
  uint64_t runtime_id(uint64_t id) const override {
    return SPDKStorageMap(io.cfg, io.addresses).runtime_id(id);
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
    void check_prefix(void* page) override {
      // This helper owns all qpairs exclusively. Only issue reads here.
      for (size_t i = 0; i < io.drives.size(); ++i) {
        auto& d = io.drives[i];
        const auto start = d.start;
        for (uint64_t pos = 0; pos < start; pos += 1ull << 20) {
          d.start = pos;
          transfer(false, i * stripe, page, 4096);
          d.start = start;
          check_prior_header(page, pos, start);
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
