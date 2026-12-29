// SPDX-License-Identifier: Apache-2.0
// Exercise the real SPDK Blobstore on an in-memory device with no PCI access.
#include "blob.h"

#include <sched.h>
#include <spdk/blob.h>
#include <spdk/env.h>
#include <spdk/thread.h>
#include <array>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <cstdio>

namespace {
using namespace ckv;
void check(bool ok) {
  if (!ok) throw std::runtime_error("Blobstore roundtrip failed");
}

struct Memory : BlobDisk {
  std::vector<char> media;
  std::deque<void*> completions;
  size_t reads = 0;
  explicit Memory(uint64_t bytes) : media(bytes) {}
  void submit(bool write, uint64_t offset, void* data, size_t n,
              void* token) override {
    check(n && offset <= media.size() && n <= media.size() - offset);
    if (!write) ++reads;
    auto* start = media.data() + offset;
    if (write)
      std::memcpy(start, data, n);
    else
      std::memcpy(data, start, n);
    completions.push_back(token);
  }
  void poll_disk() override {
    if (completions.empty()) return;
    auto* t = completions.front();
    completions.pop_front();
    BlobPool::complete(t, 0);
  }
};

// Open the same bytes through the public API, independently of the fast map.
struct Reader : spdk_bs_dev {
  Memory& mem;
  spdk_thread* thread;
  spdk_blob_store* bs = nullptr;
  spdk_blob* blob = nullptr;
  bool done = false;
  int error = 0;
  static void finish(void* p, int rc) {
    auto& r = *static_cast<Reader*>(p);
    r.error = rc;
    r.done = true;
  }
  void wait() {
    while (!done) {
      mem.poll_disk();
      spdk_thread_poll(thread, 0, 0);
    }
    check(!error);
    done = false;
  }
  template <bool Write>
  static void io(spdk_bs_dev* dev, spdk_io_channel*, void* data, uint64_t lba,
                 uint32_t n, spdk_bs_dev_cb_args* cb) {
    static_cast<Reader*>(dev)->mem.submit(Write, lba * 4096, data,
                                          uint64_t(n) * 4096, cb);
  }
  explicit Reader(Memory& m) : spdk_bs_dev{}, mem(m) {
    blockcnt = mem.media.size() / 4096;
    blocklen = phys_blocklen = 4096;
    create_channel = [](spdk_bs_dev* d) {
      return reinterpret_cast<spdk_io_channel*>(d);
    };
    destroy_channel = [](spdk_bs_dev*, spdk_io_channel*) {};
    destroy = [](spdk_bs_dev*) {};
    read = io<false>;
    write = io<true>;
    check(!spdk_thread_lib_init(nullptr, 0));
    thread = spdk_thread_create("blob-review", nullptr);
    check(thread);
    spdk_set_thread(thread);
    spdk_bs_load(
        this, nullptr,
        [](void* p, spdk_blob_store* s, int rc) {
          static_cast<Reader*>(p)->bs = s;
          finish(p, rc);
        },
        this);
    wait();
  }
  void verify(SPDKStorageAddress address, uint64_t bytes) {
    spdk_bs_open_blob(
        bs, address.blob_id,
        [](void* p, spdk_blob* b, int rc) {
          static_cast<Reader*>(p)->blob = b;
          finish(p, rc);
        },
        this);
    wait();
    auto* ch = spdk_bs_alloc_io_channel(bs);
    std::vector<char> page(4096);
    spdk_blob_io_read(blob, ch, page.data(), bytes / 4096 - 1, 1, finish, this);
    wait();
    for (char v : page) check(v == 42);
    std::fill(page.begin(), page.end(), 37);
    spdk_blob_io_write(blob, ch, page.data(), 0, 1, finish, this);
    wait();
    check(!std::memcmp(page.data(), mem.media.data() + address.logical, 4096));
    spdk_bs_free_io_channel(ch);
    spdk_blob_close(blob, finish, this);
    wait();
    spdk_bs_unload(bs, finish, this);
    wait();
    spdk_thread_exit(thread);
    while (!spdk_thread_is_exited(thread)) spdk_thread_poll(thread, 0, 0);
    spdk_set_thread(nullptr);
    spdk_thread_destroy(thread);
    spdk_thread_lib_fini();
  }
};
}  // namespace

int main() try {
  spdk_env_opts opts{};
  opts.opts_size = sizeof(opts);
  spdk_env_opts_init(&opts);
  opts.name = "ckv-blob-test";
  opts.no_huge = true;
  opts.no_pci = true;
  opts.mem_size = 128;
  // Physical CPU numbers can exceed the number of DPDK logical cores.
  auto core = "0@" + std::to_string(sched_getcpu());
  opts.core_mask = nullptr;
  opts.lcore_map = core.c_str();
  check(!spdk_env_init(&opts));
  Profile cfg{};
  cfg.ranks = 2;
  cfg.capacity = 160;
  cfg.devices = {"ram"};
  cfg.block_bytes = 33 * 4096;
  Memory disk(BlobPool::size(cfg));
  std::vector<SPDKStorageAddress> original(cfg.extent_count()),
      reloaded(original.size());
  std::array<char, 8192> index{};
  index.fill(23);
  {
    auto refuse = [&] {
      auto before = disk.media;
      bool rejected = false;
      try { BlobPool::open(cfg, disk, original.data()); }
      catch (const std::runtime_error&) { rejected = true; }
      check(rejected && before == disk.media);
    };
    refuse();  // Default open must not format even an all-zero device.
    cfg.create_blobstore = true;
    std::memcpy(disk.media.data(), "SPDKBLOB", 8);
    refuse();  // Even a signature alone protects the existing pool.
    std::memcpy(disk.media.data(), "non-spdk", 8);
    disk.media.back() = 1;  // Explicit creation accepts unrelated bytes.
    auto pool = BlobPool::open(cfg, disk, original.data());
    pool->checkpoint(true, 0, index.data(), index.size());
    auto& last = original.back();
    std::memset(disk.media.data() + last.logical + cfg.block_bytes - 4096, 42,
                4096);
  }
  cfg.create_blobstore = false;
  Reader(disk).verify(original.back(), cfg.block_bytes);
  {
    disk.reads = 0;
    auto pool = BlobPool::open(cfg, disk, reloaded.data());
    check(disk.reads < original.size() / 4);
    std::array<char, 8192> copy{};
    pool->checkpoint(false, 0, copy.data(), copy.size());
    check(index == copy);
    const SPDKStorageMap legacy(cfg, reloaded.data());
    for (size_t i = 0; i < original.size(); ++i) {
      check(legacy.persistent_id(i + 1) == original[i].blob_id);
      check(legacy.runtime_id(original[i].blob_id) == i + 1);
      check(original[i].blob_id == reloaded[i].blob_id);
      check(original[i].logical == reloaded[i].logical);
    }
  }
  // A portable Qwen block stays one 48 MiB blob across TP changes.
  cfg.format = Profile::Format::Pages;
  cfg.capacity = 1;
  cfg.ranks = 1;
  cfg.block_bytes = 48ull << 20;
  cfg.create_blobstore = true;
  Memory pages(BlobPool::size(cfg));
  SPDKStorageAddress addr{};
  {
    auto pool = BlobPool::open(cfg, pages, &addr);
    std::memset(pages.media.data() + addr.logical, 0x5a, cfg.disk_bytes());
  }
  cfg.create_blobstore = false;
  for (unsigned tp : {2, 4, 8, 1}) {
    cfg.ranks = tp;
    cfg.block_bytes = (48ull << 20) / tp;
    SPDKStorageAddress next{};
    auto pool = BlobPool::open(cfg, pages, &next);
    check(next.blob_id == addr.blob_id && next.logical == addr.logical);
    check(pages.media.at(next.logical + cfg.disk_bytes() - 1) == 0x5a);
  }
  spdk_env_fini();
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
