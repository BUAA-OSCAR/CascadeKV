// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/pool.h"
#include "ckv/flight.h"
#include <unistd.h>
#include <sys/stat.h>
#include <string>
#include <system_error>

namespace ckv::file {
// Check file types and mount boundaries on open descriptors.
struct PoolFiles {
  PoolFiles(int root, Profile&);
  void directory(int fd) const;
  void validate(const struct stat&, const char* label) const;
  struct stat regular(int fd, const char* label) const;
  void read_layout(int root, Profile&, bool required) const;
  void create_layout(int root, Profile&) const;

 private:
  dev_t device;
};

inline void check(int rc, const std::string& context) {
  if (rc < 0) throw std::system_error(errno, std::generic_category(), context);
}
struct Fd {
  int fd = -1;
  Fd() = default;
  Fd(int raw, const std::string& context) : fd(raw) { check(fd, context); }
  Fd(const Fd&) = delete;
  Fd(Fd&& o) noexcept : fd(o.fd) { o.fd = -1; }
  Fd& operator=(Fd&& o) noexcept {
    std::swap(fd, o.fd);
    return *this;
  }
  ~Fd() {
    if (fd >= 0) close(fd);
  }
  operator int() const { return fd; }
};
struct Address {
  uint64_t file, offset;
};
constexpr uint64_t target_blob_size = 1ull << 30;
inline uint64_t blocks_per_blob(uint64_t stride) {
  // Round the number of complete KV blocks to the nearest integer, ties up.
  // Profile::load guarantees 0 < stride <= 1 GiB.
  return (target_blob_size + stride / 2) / stride;
}
inline Address locate(uint64_t id, uint64_t stride) {
  auto count = blocks_per_blob(stride);
  return {(id - 1) / count, (id - 1) % count * stride};
}
// Keep the data contiguous for a single CUDA host registration. Reserve
// fence space for any aligned chunk size, independent of offline tuning.
inline uint64_t pool_span(const Profile& cfg) {
  return cfg.staging_limits.read_span(cfg.disk_bytes(),
                                      cfg.staging.read_windows);
}
inline uint64_t split_offset(const Profile& cfg, uint64_t index) {
  return cfg.write_bytes() + cfg.staging_limits.header + pool_span(cfg) +
         index * split_span(cfg);
}
struct Pool {
  Fd root, data;
  PoolFiles access;
  struct Blob {
    ino_t inode;
    uint64_t bytes;
  };
  std::vector<Blob> blobs;
  bool read_only;
  void ensure_blob(size_t index, Fd& active) const;
  Fd open_blob(size_t index) const {
    Fd fd;
    ensure_blob(index, fd);
    return fd;
  }
  std::string stage_name;
  Fd stage;
  bool fresh = false, created_stage = false;
  Pool(Profile&, const std::string& name, bool owner,
       PoolMode mode = PoolMode::Live);
  void offline_io(const Profile&, bool, uint64_t, size_t, void*, size_t);
  ~Pool();
};
}  // namespace ckv::file
