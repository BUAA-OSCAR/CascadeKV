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
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <system_error>

extern "C" uint64_t ckv_blob_first_lba(struct spdk_blob*);

namespace ckv {
namespace {
constexpr uint64_t page = 4096;
constexpr size_t buffer_bytes = 1u << 20;
uint64_t index_size(const Profile& p) {
  return Snapshot::reserved(p.capacity, stripe);
}
void require(bool condition, const char* why) {
  if (!condition) throw std::runtime_error(why);
}

struct Completion {
  bool done = false;
  int error = 0;
  spdk_blob_store* bs = nullptr;
  spdk_blob* blob = nullptr;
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
  spdk_blob_store* bs = nullptr;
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
    if (rc || !b || self.found.size() > self.cfg.store_gib) return;
    self.found.push_back({spdk_blob_get_id(b), ckv_blob_first_lba(b) * page});
  }

 public:
  Pool(Profile& p, BlobDisk& disk)
      : cfg(p),
        dev(disk, BlobPool::size(p), scratch.get()) {
    if (!scratch) throw std::bad_alloc();
    require(spdk_thread_lib_init(nullptr, 0) == 0,
            "SPDK thread library failed");
    thread = spdk_thread_create("ckv-blob", nullptr);
    if (!thread) {
      spdk_thread_lib_fini();
      throw std::runtime_error("cannot create Blobstore thread");
    }
  }
  void init(SPDKStorageAddress* map) {
    Context context(thread);
#ifndef CKV_POOL_OFFLINE
    if (cfg.formatting()) throw std::invalid_argument("use ckv-mkfs offline");
#endif
    const bool fresh = initialize_pool(cfg, dev.blockcnt, scratch.get(), buffer_bytes,
        [&](uint64_t pos, uint32_t n) {
          require(!dev.sync(false, pos, scratch.get(), n), "Blobstore superblock read failed");
        });
    if (!fresh) {
      // Never grow a store on open, even if more media is available now.
      const auto bytes = stored_bytes(scratch.get());
      if (bytes % catalog::cluster || bytes / catalog::cluster < 4 ||
          bytes > dev.blockcnt * page ||
          (!cfg.auto_store && bytes != dev.blockcnt * page))
        throw std::runtime_error("SPDK store size mismatch or outside device range");
      cfg.store_gib = bytes / catalog::cluster;
      dev.blockcnt = bytes / page;
    }
    if (cfg.capacity &&
        cfg.capacity > cfg.store_gib * catalog::cluster / cfg.disk_bytes())
      throw std::invalid_argument("capacity exceeds store_gib");
    found.reserve(cfg.store_gib + 1);
    spdk_bs_opts opts{};
    spdk_bs_opts_init(&opts, sizeof(opts));
    opts.cluster_sz = catalog::cluster;
    opts.num_md_pages = cfg.store_gib + 128;
    opts.max_md_ops = 128;
    opts.clear_method = BS_CLEAR_WITH_NONE;
    auto identity = catalog::identity(cfg);
    std::snprintf(
        opts.bstype.bstype, sizeof(opts.bstype.bstype), "CKV2-%08x",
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
      auto* blob = metadata.at(offset / catalog::cluster);
      const auto within = offset % catalog::cluster;
      n = std::min<size_t>(n, catalog::cluster - within);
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
      if (bs) {
        Completion c;
        spdk_bs_unload(bs, Completion::finish, &c);
        if (pump(c))
          std::fprintf(stderr, "CascadeKV Blobstore unload failed\n");
      }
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
  if (cfg.store_gib < 4 || cfg.store_gib > Profile::max_store_gib)
    throw std::invalid_argument("unresolved SPDK store size");
  return cfg.store_gib * catalog::cluster;
}
void BlobPool::complete(void* token, int status) {
  auto* cb = static_cast<spdk_bs_dev_cb_args*>(token);
  cb->cb_fn(cb->channel, cb->cb_arg, status);
}
std::unique_ptr<BlobPool> BlobPool::open(Profile& cfg, BlobDisk& disk,
                                         SPDKStorageAddress* map) {
  auto p = std::make_unique<Pool>(cfg, disk);
  p->init(map);
  return p;
}
}  // namespace ckv
