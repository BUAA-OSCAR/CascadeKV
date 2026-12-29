// SPDX-License-Identifier: Apache-2.0
// Only linked into the offline test helper. Never probe PCI or open a device.
#include "offline.h"
#include <spdk/env.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <sched.h>
#include <cstdlib>
#include <system_error>
#include "blob.h"

namespace ckv {
namespace {
struct FileMedia final : OfflineMedia {
  int fd = -1;
  bool started = false;
  void init(Profile& cfg) {
    const char* file = std::getenv("CKV_TEST_IMAGE");
    if (!file) throw std::runtime_error("CKV_TEST_IMAGE required");
    auto flags = O_RDWR | O_CLOEXEC | O_NOFOLLOW;
    if (cfg.formatting()) flags |= O_CREAT | O_EXCL;
    fd = open(file, flags, 0600);
    struct stat st{};
    if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_nlink != 1 ||
        st.st_uid != geteuid() || flock(fd, LOCK_EX | LOCK_NB))
      throw std::runtime_error("bad test image");
    if (cfg.auto_store) {
      const char* mib = std::getenv("CKV_TEST_MEMBER_MIB");
      if (!mib) throw std::runtime_error("test namespace size required");
      size_named_store(cfg, std::stoull(mib) << 20);
    }
    off_t bytes = BlobPool::size(cfg);
    if (cfg.formatting() ? ftruncate(fd, bytes) : st.st_size > bytes || (!cfg.auto_store && st.st_size != bytes))
      throw std::runtime_error("wrong test image size");
    // Seed only a newly created private test image, beyond the header scan.
    if (cfg.formatting() && std::getenv("CKV_TEST_NONZERO_TAIL") &&
        pwrite(fd, "X", 1, bytes - 1) != 1)
      throw std::runtime_error("cannot seed nonzero test image");
    spdk_env_opts opts{};
    opts.opts_size = sizeof(opts);
    spdk_env_opts_init(&opts);
    opts.name = "ckv-pool-test";
    opts.no_huge = opts.no_pci = true;
    opts.mem_size = 128;
    auto core = "0@" + std::to_string(sched_getcpu());
    opts.core_mask = nullptr;
    opts.lcore_map = core.c_str();
    if (spdk_env_init(&opts)) throw std::runtime_error("SPDK test init failed");
    started = true;
  }
  void check_prefix(void*) override {}
  void transfer(bool write, uint64_t off, void* p, size_t n) override {
    if (write && n > (4u << 20) && std::getenv("CKV_TEST_IO_ERROR"))
      throw std::runtime_error("injected transfer failure");
    // Crash injection is only in the private-file test transport. Kill the
    // process without closing the Blobstore, on either side of publication.
    const char* stop = std::getenv("CKV_TEST_CRASH_DIRECTORY");
    bool header =
        stop && write && n == 4096 &&
        (!std::memcmp(p, "CCKVDIR2", 8) || !std::memcmp(p, "CCKVDIR3", 8));
    if (header && !std::strcmp(stop, "before")) {
      std::fprintf(stderr, "crashed before directory commit\n");
      _exit(82);
    }
    auto done = write ? pwrite(fd, p, n, off) : pread(fd, p, n, off);
    if (done != ssize_t(n))
      throw std::runtime_error("short test image transfer");
    if (write && n == 4096 && std::getenv("CKV_TEST_CRASH_SNAPSHOT") &&
        !std::memcmp(p, "CCKBLOB1", 8)) {
      std::fprintf(stderr, "crashed after first snapshot header\n");
      _exit(84);
    }
    if (header && !std::strcmp(stop, "after")) {
      std::fprintf(stderr, "crashed after directory commit\n");
      _exit(83);
    }
  }
  ~FileMedia() override {
    if (started) spdk_env_fini();
    if (fd >= 0) close(fd);
  }
};
}  // namespace
std::unique_ptr<OfflineMedia> open_media(Profile& cfg) {
  auto disk = std::make_unique<FileMedia>();
  disk->init(cfg);
  return disk;
}
}  // namespace ckv
