// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/profile.h"
#include "ckv/io.h"

#include <spdk/accel.h>
#include <spdk/bdev_module.h>
#include <spdk/env.h>
#include <spdk/thread.h>
extern "C" {
#include "bdev_malloc.h"
}
#include <sched.h>
#include <deque>
#include <stdexcept>

// One SPDK thread moves from the initializing worker to its I/O owner.
// The metadata service uses the test snapshot device in a separate process.
class MallocBdev final {
  uint64_t stride = 0;
  unsigned rank = 0;
  spdk_thread* thread = nullptr;
  spdk_bdev* bdev = nullptr;
  spdk_bdev_desc* desc = nullptr;
  spdk_io_channel* channel = nullptr;
  bool env = false, threads = false, buffers = false, accel = false,
       devices = false;

  static void check(int rc, const char* action) {
    if (rc)
      throw std::runtime_error(std::string(action) + ": " + std::to_string(rc));
  }

  void finish(void (*fn)(void (*)(void*), void*)) {
    bool done = false;
    fn([](void* ctx) { *static_cast<bool*>(ctx) = true; }, &done);
    while (!done) poll_disk();
  }

  struct Pending {
    std::deque<ckv_result>* done;
    ckv_result result;
  };
  static void data_done(spdk_bdev_io* io, bool ok, void* ctx) {
    std::unique_ptr<Pending> p(static_cast<Pending*>(ctx));
    spdk_bdev_free_io(io);
    if (!ok) p->result.status = -EIO;
    p->done->push_back(p->result);
  }

 public:
  void init(const ckv::Profile& cfg, unsigned worker_rank) {
    rank = worker_rank;
    stride = cfg.block_bytes;
    if (cfg.priority)
      throw std::invalid_argument("malloc bdev requires read_priority=false");
    cpu_set_t mask;
    check(sched_getaffinity(0, sizeof(mask), &mask), "get CPU affinity");
    auto list = "0@" + std::to_string(cfg.cores[rank]);
    spdk_env_opts opts{};
    opts.opts_size = sizeof(opts);
    spdk_env_opts_init(&opts);
    opts.name = "ckv-malloc";
    opts.core_mask = nullptr;
    opts.lcore_map = list.c_str();
    opts.no_pci = true;
    opts.iova_mode = "va";
    opts.hugedir = std::getenv("CKV_HUGEDIR");
    opts.unlink_hugepage = true;
    static bool initialized = false;
    int rc = spdk_env_init(initialized ? nullptr : &opts);
    sched_setaffinity(0, sizeof(mask), &mask);
    check(rc, "SPDK env");
    env = initialized = true;
    check(spdk_thread_lib_init(nullptr, 0), "SPDK threads");
    threads = true;
    thread = spdk_thread_create("ckv-malloc", nullptr);
    if (!thread) throw std::runtime_error("create SPDK thread");
    bind();
    check(spdk_iobuf_initialize(), "iobuf");
    buffers = true;
    check(spdk_accel_initialize(), "accel");
    accel = true;
    int status = -EINPROGRESS;
    spdk_bdev_initialize(
        [](void* ctx, int error) { *static_cast<int*>(ctx) = error; }, &status);
    while (status == -EINPROGRESS) poll_disk();
    check(status, "bdev init");
    devices = true;
    malloc_bdev_opts disk{};
    disk.block_size = disk.physical_block_size = 4096;
    // Each rank owns a volatile device. No persistent store or directory.
    disk.num_blocks = cfg.extent_count() * (stride / disk.block_size);
    check(create_malloc_disk(&bdev, &disk), "create malloc bdev");
    check(spdk_bdev_open_ext(
              spdk_bdev_get_name(bdev), true,
              [](spdk_bdev_event_type, spdk_bdev*, void*) {}, nullptr, &desc),
          "open bdev");
    channel = spdk_bdev_get_io_channel(desc);
    if (!channel) throw std::runtime_error("get bdev channel");
    std::fprintf(stderr,
                 "CascadeKV rank=%u %s no_pci=1 WRR=off staging=spdk_dma "
                 "block_size=4096 blocks=%lu\n",
                 rank, spdk_bdev_get_name(bdev), disk.num_blocks);
    spdk_set_thread(nullptr);
  }

  void bind() { spdk_set_thread(thread); }
  void poll_disk() { spdk_thread_poll(thread, 0, 0); }
  int transfer(bool write, uintptr_t block, uint64_t pos, void* data,
               uint64_t n, uint64_t id, std::deque<ckv_result>& done) {
    auto* p = new Pending{&done, {id, 0, n}};
    auto issue = write ? spdk_bdev_write : spdk_bdev_read;
    int rc = issue(desc, channel, data, (block - 1) * stride + pos, n,
                   data_done, p);
    if (rc) delete p;
    return rc;
  }

  ~MallocBdev() {
    if (thread) {
      bind();
      if (channel) {
        spdk_bdev_io_stat stat{};
        spdk_bdev_get_io_stat(bdev, channel, &stat, SPDK_BDEV_RESET_STAT_NONE);
        std::fprintf(stderr,
                     "CascadeKV malloc bdev rank=%u reads=%lu bytes_read=%lu "
                     "writes=%lu bytes_written=%lu\n",
                     rank, stat.num_read_ops, stat.bytes_read,
                     stat.num_write_ops, stat.bytes_written);
        spdk_put_io_channel(channel);
      }
      if (desc) spdk_bdev_close(desc);
      if (devices) finish(spdk_bdev_finish);
      if (accel) finish(spdk_accel_finish);
      if (buffers) finish(spdk_iobuf_finish);
      spdk_thread_exit(thread);
      while (!spdk_thread_is_exited(thread)) poll_disk();
      spdk_set_thread(nullptr);
      spdk_thread_destroy(thread);
    }
    if (threads) spdk_thread_lib_fini();
    if (env) spdk_env_fini();
  }
};
