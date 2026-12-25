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
constexpr uint64_t blob_size = 1ull << 30;
inline Address locate(uint64_t id, uint64_t stride) {
  auto count = blob_size / stride;
  return {(id - 1) / count, (id - 1) % count * stride};
}
uint64_t stage_bytes(const Profile&);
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
