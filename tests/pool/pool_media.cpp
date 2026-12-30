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
#include "member.h"

namespace ckv {
namespace {
struct FileMedia final : OfflineMedia {
  std::vector<int> files;
  std::vector<std::string> names;
  uint64_t start = 0;
  bool started = false;
  unsigned member_writes = 0;
  void init(Profile& cfg) {
    const char* file = std::getenv("CKV_TEST_IMAGE");
    if (!file) throw std::runtime_error("CKV_TEST_IMAGE required");
    start = member::start(cfg);
    const auto* mib = std::getenv("CKV_TEST_MEMBER_MIB");
    if (cfg.auto_store) {
      if (!mib) throw std::runtime_error("test namespace size required");
      member::size_store(cfg, std::stoull(mib) << 20);
    }
    for (size_t i = 0; i < cfg.devices.size(); ++i) {
      std::string path(file);
      if (std::getenv("CKV_TEST_MULTI")) path += "." + cfg.devices[i];
      auto flags = O_RDWR | O_CLOEXEC | O_NOFOLLOW;
      bool created = false;
      int fd = open(path.c_str(), flags);
      if (fd < 0 && errno == ENOENT && cfg.formatting() && !cfg.force_format) {
        fd = open(path.c_str(), flags | O_CREAT | O_EXCL, 0600);
        created = true;
      }
      struct stat st{};
      if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_nlink != 1 ||
          st.st_uid != geteuid() || flock(fd, LOCK_EX | LOCK_NB))
        throw std::runtime_error("bad test image");
      files.push_back(fd);
      names.push_back("test-ns-" + cfg.devices[i]);
      lengths.push_back(member::length(cfg, i));
      uint64_t bytes = start + lengths.back() + member::prefix;
      if (created && ftruncate(fd, bytes)) throw std::runtime_error("cannot grow test image");
      if ((!cfg.auto_store || cfg.formatting()) && capacity(i) < bytes)
        throw std::runtime_error("wrong test image size");
      if (created && std::getenv("CKV_TEST_NONZERO_TAIL") &&
          pwrite(fd, "X", 1, bytes - member::prefix - 1) != 1)
        throw std::runtime_error("cannot seed nonzero test image");
    }
    unsigned char page[4096];
    start = member::resolve(cfg, *this, page);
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
  uint64_t capacity(size_t i) const override {
    struct stat st{};
    if (fstat(files.at(i), &st)) throw std::runtime_error("stat test image");
    return st.st_size;
  }
  std::string serial(size_t i) const override { return names.at(i); }
  void member_io(bool write, size_t i, uint64_t pos, void* data, size_t n) override {
    int fd = files.at(i);
    if (pos + n > capacity(i)) throw std::runtime_error("image out of bounds");
    auto done = write ? pwrite(fd, data, n, pos) : pread(fd, data, n, pos);
    if (done != ssize_t(n)) throw std::runtime_error("short test transfer");
    // transfer() also calls member_io for Blobstore data. Count only the
    // four fixed member records, never writes to the store being replaced.
    if (write && (pos < member::prefix || pos >= member::limit(capacity(i)))) {
      ++member_writes;
      const char* stop = std::getenv("CKV_TEST_STOP_AFTER_MEMBER_WRITE");
      if (stop && member_writes == std::strtoul(stop, nullptr, 10)) _exit(86);
    }
  }
  void check_blank(size_t i, uint64_t begin, uint64_t end, void* dma) override {
    // Skip only holes known to read as zeros in the sparse test files.
    auto pos = lseek(files[i], begin, SEEK_DATA);
    if (pos < 0 && errno == ENXIO) return;
    if (pos >= 0) begin = pos;
    OfflineMedia::check_blank(i, begin, end, dma);
  }
  std::vector<uint64_t> lengths;
  void discard_range() override {
    for (size_t i = 0; i < files.size(); ++i)
      if (fallocate(files[i], FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                    start, lengths[i]))
        throw std::runtime_error("test discard failed");
  }
  void transfer(bool write, uint64_t off, void* p, size_t n) override {
    if (write && n > (4u << 20) && std::getenv("CKV_TEST_IO_ERROR"))
      throw std::runtime_error("injected transfer failure");
    // Crash injection is only in the private-file test transport. Kill the
    // process without closing the Blobstore, on either side of publication.
    const char* stop = std::getenv("CKV_TEST_CRASH_DIRECTORY");
    bool header = stop && write && n == 4096 && !std::memcmp(p, "CCKVDIR3", 8);
    if (header && !std::strcmp(stop, "before")) {
      std::fprintf(stderr, "crashed before directory commit\n");
      _exit(82);
    }
    for (size_t done = 0; done < n;) {
      auto a = locate(off + done, n - done, files.size());
      member_io(write, a.device, start + a.offset,
                static_cast<char*>(p) + done, a.length);
      done += a.length;
    }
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
    for (int fd : files) close(fd);
  }
};
}  // namespace
std::unique_ptr<OfflineMedia> open_media(Profile& cfg) {
  auto disk = std::make_unique<FileMedia>();
  disk->init(cfg);
  return disk;
}
}  // namespace ckv
