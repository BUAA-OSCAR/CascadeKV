// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/profile.h"
#include <unistd.h>
#include <string>
#include <system_error>

namespace ckv::file {
inline void check(int rc, const std::string& context) {
  if (rc < 0) throw std::system_error(errno, std::generic_category(), context);
}
struct Fd {
  int fd = -1;
  Fd() = default;
  Fd(int raw, const std::string& context) : fd(raw) { check(fd, context); }
  Fd(const Fd&) = delete;
  Fd(Fd&& o) noexcept : fd(o.fd) { o.fd = -1; }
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
std::string geometry(const Profile&);
uint64_t stage_bytes(const Profile&);
std::string validate_probe(const Profile&, int fd);
struct Pool {
  Fd root, data;
  std::vector<Fd> files;
  std::string stage_name;
  Fd stage;
  bool fresh = false, created_stage = false;
  Pool(const Profile&, const std::string& name, bool owner);
  ~Pool();
};
}  // namespace ckv::file
