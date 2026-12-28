// SPDX-License-Identifier: Apache-2.0
// Host-only backing for the service tests. Never linked into ckv-meta.
#include "ckv/snapshot.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cstdlib>
#include <stdexcept>

namespace ckv {
namespace {
class TestDevice final : public SnapshotDevice {
  int fd;

 public:
  explicit TestDevice(const Profile& cfg) {
    auto path = std::getenv("CKV_TEST_MEDIA");
    fd =
        path ? open(path, O_RDWR | O_CREAT, 0600) : memfd_create("snapshot", 0);
    if (fd < 0 ||
        ftruncate(fd, Snapshot::reserved(cfg.capacity, cfg.disk_shards(), stripe)))
      throw std::runtime_error("cannot open test snapshot");
  }
  ~TestDevice() override { close(fd); }
  uint64_t persistent_id(uint64_t ref) const override { return ref + 100; }
  uint64_t runtime_id(uint64_t id) const override { return id - 100; }
  void transfer(bool write, uint64_t offset, void* data,
                size_t bytes) override {
    auto n = write ? pwrite(fd, data, bytes, offset)
                   : pread(fd, data, bytes, offset);
    if (n != ssize_t(bytes))
      throw std::runtime_error("test snapshot I/O failed");
  }
};
}  // namespace
std::unique_ptr<SnapshotDevice> open_snapshot_device(Profile& cfg,
                                                     const std::string&) {
  return std::make_unique<TestDevice>(cfg);
}
}  // namespace ckv
