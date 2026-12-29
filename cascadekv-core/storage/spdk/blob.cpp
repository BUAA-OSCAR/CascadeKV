// SPDX-License-Identifier: Apache-2.0
#include "blob.h"
#include "directory.h"
#include "format_guard.h"
#include "ckv/snapshot.h"
#include <spdk/blob.h>
#include <spdk/thread.h>
#include <spdk/env.h>
#include <spdk/crc32.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <system_error>
#include <unordered_set>

extern "C" uint64_t ckv_blob_first_lba(struct spdk_blob*);

namespace ckv {
namespace {
constexpr uint64_t page = 4096;
constexpr size_t buffer_bytes = 1u << 20;
constexpr size_t batch = 32;
uint64_t index_size(const Profile& p) {
  return Snapshot::reserved(p.capacity, stripe);
}
uint64_t index_clusters(const Profile& p) {
  return (index_size(p) + p.disk_bytes() - 1) / p.disk_bytes();
}
uint32_t md_pages(const Profile& p) {
  if (p.extent_count() > UINT32_MAX - 256)
    throw std::invalid_argument("too many blobs");
  return uint32_t(p.extent_count() + 128);
}
void require(bool condition, const char* why) {
  if (!condition) throw std::runtime_error(why);
}

struct Completion {
  bool done = false;
  int error = 0;
  spdk_blob_store* bs = nullptr;
  spdk_blob* blob = nullptr;
  spdk_blob_id id = SPDK_BLOBID_INVALID;
  static void finish(void* ctx, int rc) {
    auto& c = *static_cast<Completion*>(ctx);
    c.done = true;
    c.error = rc;
  }
  static void opened(void* ctx, spdk_blob* b, int rc) {
    static_cast<Completion*>(ctx)->blob = b;
    finish(ctx, rc);
  }
  static void loaded(void* ctx, spdk_blob_store* bs, int rc) {
    static_cast<Completion*>(ctx)->bs = bs;
    finish(ctx, rc);
  }
  static void created(void* ctx, spdk_blob_id id, int rc) {
    static_cast<Completion*>(ctx)->id = id;
    finish(ctx, rc);
  }
};

// Blobstore operates on the same striped namespace as the worker qpairs.
// Only scalar metadata / super-blob operations reach this adapter.
struct Device : spdk_bs_dev {
  BlobDisk& disk;
  void* scratch;
  // SPDK opens one blob at a time on load. Serve adjacent 4 KiB metadata
  // pages from the same DMA window, only during that exclusive scan.
  bool scanning = false;
  uint64_t first = 0, end = 0, requested = 0;
  void* dest = nullptr;
  spdk_bs_dev_cb_args* pending = nullptr;
  Device(BlobDisk& d, uint64_t bytes, void* tmp)
      : spdk_bs_dev{}, disk(d), scratch(tmp) {
    blocklen = phys_blocklen = page;
    blockcnt = bytes / page;
    create_channel = [](spdk_bs_dev* dev) {
      return reinterpret_cast<spdk_io_channel*>(dev);
    };
    destroy_channel = [](spdk_bs_dev*, spdk_io_channel*) {};
    destroy = [](spdk_bs_dev*) {};
    read = io<false>;
    write = io<true>;
    // Persistent pools use FUA on every write. Scratch pools do not
    // promise durability. Neither pool discards or resizes clusters.
    flush = [](spdk_bs_dev*, spdk_io_channel*, spdk_bs_dev_cb_args* cb) {
      BlobPool::complete(cb, 0);
    };
    unmap = [](spdk_bs_dev*, spdk_io_channel*, uint64_t, uint64_t,
               spdk_bs_dev_cb_args* cb) { BlobPool::complete(cb, 0); };
    write_zeroes = [](spdk_bs_dev* dev, spdk_io_channel*, uint64_t lba,
                      uint64_t n, spdk_bs_dev_cb_args* cb) {
      auto& self = *static_cast<Device*>(dev);
      if (!self.valid(lba, n)) return BlobPool::complete(cb, -EINVAL);
      std::memset(self.scratch, 0, buffer_bytes);
      while (n) {
        auto len = std::min<uint64_t>(n, buffer_bytes / page);
        int rc = self.sync(true, lba, self.scratch, len);
        if (rc) return BlobPool::complete(cb, rc);
        n -= len;
        lba += len;
      }
      BlobPool::complete(cb, 0);
    };
  }
  bool valid(uint64_t lba, uint64_t count) const {
    return count && lba < blockcnt && count <= blockcnt - lba;
  }
  template <bool Write>
  static void io(spdk_bs_dev* dev, spdk_io_channel*, void* data, uint64_t lba,
                 uint32_t count, spdk_bs_dev_cb_args* cb) {
    auto& self = *static_cast<Device*>(dev);
    if (!self.valid(lba, count)) return BlobPool::complete(cb, -EINVAL);
    if (Write) self.end = 0;
    if (!Write && self.scanning && count == 1 && lba && data != self.scratch &&
        !self.pending) {
      self.requested = lba;
      self.dest = data;
      self.pending = cb;
      return;
    }
    self.disk.submit(Write, lba * page, data, count * page, cb);
  }
  int sync(bool write, uint64_t lba, void* data, uint32_t count) {
    Completion result;
    spdk_bs_dev_cb_args cb{[](spdk_io_channel*, void* ctx, int rc) {
                             Completion::finish(ctx, rc);
                           },
                           nullptr, &result};
    (write ? this->write : this->read)(this, nullptr, data, lba, count, &cb);
    while (!result.done) disk.poll_disk();
    return result.error;
  }
  void poll() {
    if (!pending) return disk.poll_disk();
    // Deliver one page per poll. Completing inline would recurse through
    // spdk_bs_iter_next for every cached page.
    if (requested < first || requested >= end) {
      first = requested;
      end = std::min(blockcnt, first + buffer_bytes / page);
      if (sync(false, first, scratch, end - first)) {
        // A failed adjacent page need not invalidate the requested one.
        end = 0;
        auto* cb = pending;
        pending = nullptr;
        disk.submit(false, requested * page, dest, page, cb);
        return;
      }
    }
    std::memcpy(dest, static_cast<char*>(scratch) + (requested - first) * page,
                page);
    auto* cb = pending;
    pending = nullptr;
    BlobPool::complete(cb, 0);
  }
};

class Pool final : public BlobPool {
  Profile& cfg;
  std::unique_ptr<void, decltype(&spdk_dma_free)> scratch{
      spdk_dma_zmalloc(buffer_bytes, page, nullptr), spdk_dma_free};
  Device dev;
  spdk_thread* thread;
  bool owns_thread;
  spdk_blob_store* bs = nullptr;
  spdk_blob* index = nullptr;  // Legacy single-pool store.
  std::vector<spdk_blob*> metadata;
  uint64_t snapshot_base = 0;
  spdk_io_channel* channel = nullptr;
  std::vector<SPDKStorageAddress> found;
  struct Context {
    spdk_thread* previous = spdk_get_thread();
    explicit Context(spdk_thread* t) { spdk_set_thread(t); }
    ~Context() { spdk_set_thread(previous); }
  };
  int pump(Completion& c) {
    while (!c.done) {
      dev.poll();
      spdk_thread_poll(thread, 0, 0);
    }
    return c.error;
  }
  void wait(Completion& c, const char* name) {
    if (pump(c))
      throw std::system_error(-c.error, std::generic_category(), name);
  }
  static void visit(void* ctx, spdk_blob* b, int rc) {
    auto& self = *static_cast<Pool*>(ctx);
    if (rc || !b ||
        self.found.size() >
            (self.cfg.store_gib ? self.cfg.store_gib : self.cfg.extent_count()))
      return;
    self.found.push_back({spdk_blob_get_id(b), ckv_blob_first_lba(b) * page});
  }
  void create_data() {
    spdk_blob_opts opts{};
    spdk_blob_opts_init(&opts, sizeof(opts));
    opts.num_clusters = 1;
    // One run per KVCache blob fits in the inline extent descriptor.
    opts.use_extent_table = false;
    opts.clear_method = BLOB_CLEAR_WITH_NONE;
    while (found.size() < cfg.extent_count()) {
      std::array<Completion, batch> ops{};
      size_t n =
          std::min<uint64_t>(ops.size(), cfg.extent_count() - found.size());
      for (size_t i = 0; i < n; ++i)
        spdk_bs_create_blob_ext(bs, &opts, Completion::created, &ops[i]);
      finish_batch(ops, n, "create KVCache blobs");
      for (size_t i = 0; i < n; ++i) {
        auto id = ops[i].id;
        ops[i] = {};
        spdk_bs_open_blob(bs, id, Completion::opened, &ops[i]);
      }
      finish_batch(ops, n, "open KVCache blobs");
      for (size_t i = 0; i < n; ++i) {
        auto b = ops[i].blob;
        visit(this, b, 0);
        ops[i] = {};
        spdk_blob_close(b, Completion::finish, &ops[i]);
      }
      finish_batch(ops, n, "close KVCache blobs");
    }
  }
  void finish_batch(std::array<Completion, batch>& ops, size_t n,
                    const char* op) {
    int err = 0;
    for (size_t i = 0; i < n; ++i)
      if (pump(ops[i])) err = ops[i].error;
    if (err) throw std::system_error(-err, std::generic_category(), op);
  }
  void open_index(bool fresh) {
    Completion c;
    if (fresh) {
      spdk_blob_opts opts{};
      spdk_blob_opts_init(&opts, sizeof(opts));
      opts.num_clusters = index_clusters(cfg);
      opts.use_extent_table = false;
      opts.clear_method = BLOB_CLEAR_WITH_NONE;
      spdk_bs_create_blob_ext(bs, &opts, Completion::created, &c);
    } else
      spdk_bs_get_super(bs, Completion::created, &c);
    wait(c, "get CascadeKV index blob");
    auto id = c.id;
    Completion opened;
    spdk_bs_open_blob(bs, id, Completion::opened, &opened);
    wait(opened, "open CascadeKV index blob");
    index = opened.blob;
    require(
        spdk_blob_get_num_allocated_clusters(index) == index_clusters(cfg) &&
            !spdk_blob_is_thin_provisioned(index),
        "invalid index blob");
    channel = spdk_bs_alloc_io_channel(bs);
    require(channel, "no Blobstore I/O channel");
    if (fresh) {
      std::array<char, 2 * page> empty{};
      checkpoint(true, 0, empty.data(), empty.size());
      Completion publish;
      spdk_bs_set_super(bs, id, Completion::finish, &publish);
      wait(publish, "publish CascadeKV index blob");
    } else {
      auto it = std::find_if(found.begin(), found.end(), [&](auto& record) {
        return record.blob_id == id;
      });
      require(it != found.end(), "missing super blob");
      found.erase(it);
    }
  }

 public:
  Pool(Profile& p, BlobDisk& disk, spdk_thread* owner)
      : cfg(p),
        dev(disk, BlobPool::size(p), scratch.get()),
        thread(owner),
        owns_thread(!owner) {
    if (!scratch) throw std::bad_alloc();
    if (!owns_thread) return;
    require(spdk_thread_lib_init(nullptr, 0) == 0,
            "SPDK thread library failed");
    thread = spdk_thread_create("ckv-blob", nullptr);
    if (!thread) {
      spdk_thread_lib_fini();
      throw std::runtime_error("cannot create Blobstore thread");
    }
  }
  void init(SPDKStorageAddress* map) {
    auto started = std::chrono::steady_clock::now();
    Context context(thread);
    const bool named = cfg.store_gib != 0;
    if (named &&
        cfg.create_blobstore != (cfg.action == Profile::Action::Format))
      throw std::invalid_argument("use ckv-mkfs for a named store");
    const bool fresh = initialize_pool(cfg, dev.blockcnt, scratch.get(), buffer_bytes,
        [&](uint64_t pos, uint32_t n) {
          require(!dev.sync(false, pos, scratch.get(), n), "Blobstore superblock read failed");
          if (named && cfg.create_blobstore) {
            auto* p = static_cast<unsigned char*>(scratch.get());
            require(std::all_of(p, p + page, [](auto b) { return !b; }),
                    "refusing to format nonzero store header");
          }
        });
    if (named && !fresh) {
      // Never grow a store on open, even if more media is available now.
      const auto bytes = stored_bytes(scratch.get());
      if (bytes % catalog::cluster || bytes / catalog::cluster < 4 ||
          bytes > dev.blockcnt * page ||
          (!cfg.auto_store && bytes != dev.blockcnt * page))
        throw std::runtime_error("SPDK store size mismatch or outside device range");
      cfg.store_gib = bytes / catalog::cluster;
      dev.blockcnt = bytes / page;
    }
    if (named && cfg.capacity &&
        cfg.capacity > cfg.store_gib * catalog::cluster / cfg.disk_bytes())
      throw std::invalid_argument("capacity exceeds store_gib");
    found.reserve((named ? cfg.store_gib : cfg.extent_count()) + 1);
    spdk_bs_opts opts{};
    spdk_bs_opts_init(&opts, sizeof(opts));
    opts.cluster_sz = named ? catalog::cluster : cfg.disk_bytes();
    opts.num_md_pages = named ? cfg.store_gib + 128 : md_pages(cfg);
    opts.max_md_ops = 128;
    opts.clear_method = BS_CLEAR_WITH_NONE;
    auto identity = named ? catalog::identity(cfg) : cfg.storage_identity();
    std::snprintf(
        opts.bstype.bstype, sizeof(opts.bstype.bstype),
        named ? "CKV2-%08x" : "CKV1-%08x",
        spdk_crc32c_update(identity.data(), identity.size(), UINT32_MAX));
    opts.iter_cb_fn = visit;
    opts.iter_cb_arg = this;
    Completion c;
    dev.scanning = !fresh;
    if (fresh)
      spdk_bs_init(&dev, &opts, Completion::loaded, &c);
    else
      spdk_bs_load(&dev, &opts, Completion::loaded, &c);
    wait(c, fresh ? "initialize Blobstore"
                  : "load Blobstore (check profile and range)");
    dev.scanning = false;
    bs = c.bs;
    if (named) {
      const auto span = catalog::open(
          cfg, bs, found, map, snapshot_tag,
          [&] {
            dev.poll();
            spdk_thread_poll(thread, 0, 0);
          },
          [&](bool write, uint64_t off, void* data, size_t bytes) {
            require(!(off % page) && bytes && !(bytes % page) &&
                        bytes <= buffer_bytes,
                    "invalid directory transfer");
            if (write) std::memcpy(scratch.get(), data, bytes);
            require(!dev.sync(write, off / page, scratch.get(), bytes / page),
                    "directory transfer failed");
            if (!write) std::memcpy(data, scratch.get(), bytes);
          });
      std::vector<SPDKStorageAddress>().swap(found);
      if (span.blobs.empty()) return;  // store-only maintenance
      snapshot_base = span.offset;
      metadata.reserve(span.blobs.size());
      for (auto id : span.blobs) {
        Completion opened;
        spdk_bs_open_blob(bs, id, Completion::opened, &opened);
        wait(opened, "open pool metadata blob");
        metadata.push_back(opened.blob);
      }
      channel = spdk_bs_alloc_io_channel(bs);
      require(channel, "cannot allocate metadata channel");
      return;
    }
    require(spdk_bs_get_cluster_size(bs) == cfg.disk_bytes() &&
                spdk_bs_get_io_unit_size(bs) == page,
            "wrong Blobstore geometry");
    if (fresh) create_data();
    open_index(fresh);
    require(found.size() == cfg.extent_count(), "incomplete Blobstore pool");
    std::sort(found.begin(), found.end(),
              [](auto& a, auto& b) { return a.blob_id < b.blob_id; });
    std::unordered_set<uint64_t> occupied;
    for (size_t i = 0; i < found.size(); ++i) {
      auto loc = found[i];
      require(loc.logical && loc.logical % cfg.disk_bytes() == 0 &&
                  loc.logical <= dev.blockcnt * page - cfg.disk_bytes() &&
                  occupied.insert(loc.logical).second &&
                  (!i || found[i - 1].blob_id != loc.blob_id),
              "invalid KVCache blob map");
      map[i] = loc;
    }
    std::fprintf(stderr,
                 "CascadeKV Blobstore %s blobs=%zu cluster=%lu super=%lu "
                 "first_id=%lu init_us=%ld\n",
                 fresh ? "initialized" : "loaded", found.size(),
                 cfg.disk_bytes(), spdk_blob_get_id(index), map[0].blob_id,
                 std::chrono::duration_cast<std::chrono::microseconds>(
                     std::chrono::steady_clock::now() - started)
                     .count());
    std::vector<SPDKStorageAddress>().swap(found);
  }
  void checkpoint(bool write, uint64_t offset, void* data,
                  size_t bytes) override {
    Context context(thread);
    const auto limit = index_size(cfg);
    if ((offset | bytes) % page || offset > limit || bytes > limit - offset)
      throw std::out_of_range("outside index blob");
    offset += snapshot_base;
    auto* p = static_cast<char*>(data);
    while (bytes) {
      auto n = std::min<size_t>(bytes, buffer_bytes);
      auto* blob = index;
      auto within = offset;
      if (cfg.store_gib) {
        blob = metadata.at(offset / catalog::cluster);
        within = offset % catalog::cluster;
        n = std::min<size_t>(n, catalog::cluster - within);
      }
      if (write) std::memcpy(scratch.get(), p, n);
      Completion c;
      (write ? spdk_blob_io_write : spdk_blob_io_read)(
          blob, channel, scratch.get(), within / page, n / page,
          Completion::finish, &c);
      wait(c, "Blobstore checkpoint");
      if (!write) std::memcpy(p, scratch.get(), n);
      p += n;
      offset += n;
      bytes -= n;
    }
  }
  void close() {
    {
      Context context(thread);
      if (channel) spdk_bs_free_io_channel(channel);
      for (auto* blob : metadata) {
        Completion c;
        spdk_blob_close(blob, Completion::finish, &c);
        if (pump(c)) std::fprintf(stderr, "CascadeKV metadata close failed\n");
      }
      if (index) {
        Completion c;
        spdk_blob_close(index, Completion::finish, &c);
        if (pump(c)) std::fprintf(stderr, "CascadeKV index close failed\n");
      }
      if (bs) {
        Completion c;
        spdk_bs_unload(bs, Completion::finish, &c);
        if (pump(c))
          std::fprintf(stderr, "CascadeKV Blobstore unload failed\n");
      }
      if (!owns_thread) return;
      spdk_thread_exit(thread);
      while (!spdk_thread_is_exited(thread)) spdk_thread_poll(thread, 0, 0);
    }
    spdk_thread_destroy(thread);
    spdk_thread_lib_fini();
  }
  ~Pool() noexcept override {
    try {
      close();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "CascadeKV Blobstore shutdown failed: %s\n",
                   e.what());
    }
  }
};
}  // namespace
uint64_t BlobPool::size(const Profile& cfg) {
  if (cfg.store_gib) return cfg.store_gib * catalog::cluster;
  if (cfg.auto_store) throw std::logic_error("unresolved SPDK store size");
  const auto md = uint64_t(md_pages(cfg)) * page;
  // Leave room for Blobstore bitmaps, page padding and the index blob.
  const auto n = cfg.extent_count() + index_clusters(cfg) + 2 +
                 (md + md / 128 + 16 * page) / cfg.disk_bytes();
  if (n > UINT32_MAX ||
      n > (UINT64_MAX - cfg.offset_bytes * cfg.devices.size()) /
              cfg.disk_bytes())
    throw std::invalid_argument("Blobstore capacity overflow");
  return n * cfg.disk_bytes();
}
void BlobPool::complete(void* token, int status) {
  auto* cb = static_cast<spdk_bs_dev_cb_args*>(token);
  cb->cb_fn(cb->channel, cb->cb_arg, status);
}
std::unique_ptr<BlobPool> BlobPool::open(Profile& cfg, BlobDisk& disk,
                                         SPDKStorageAddress* map,
                                         spdk_thread* owner) {
  auto p = std::make_unique<Pool>(cfg, disk, owner);
  p->init(map);
  return p;
}
}  // namespace ckv
