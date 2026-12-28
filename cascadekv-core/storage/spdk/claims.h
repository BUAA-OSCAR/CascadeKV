// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdexcept>
#include <string>
#include <vector>

#include "ckv/profile.h"
namespace ckv {
class Claim {
 public:
  Claim(const Claim&) = delete;
  Claim& operator=(const Claim&) = delete;
  Claim(Claim&& c) noexcept : fd_(c.fd_) { c.fd_ = -1; }
  ~Claim() {
    if (fd_ >= 0) close(fd_);
  }
  explicit Claim(const std::string& name) {
    auto path = "/dev/shm/ckv-" + name;
    fd_ = open(path.c_str(), O_CREAT | O_CLOEXEC | O_RDWR | O_NOFOLLOW, 0600);
    struct stat st{};
    if (fd_ < 0 || fstat(fd_, &st) || !S_ISREG(st.st_mode) ||
        st.st_nlink != 1 || st.st_uid != geteuid()) {
      if (fd_ >= 0) close(fd_);
      throw std::runtime_error("cannot open " + name);
    }
  }
  bool try_exclusive() { return flock(fd_, LOCK_EX | LOCK_NB) == 0; }
  void shared() {
    if (flock(fd_, LOCK_SH | LOCK_NB))
      throw std::runtime_error("SPDK pool is shutting down");
  }
  void exclusive() {
    if (!try_exclusive()) throw std::runtime_error("I/O core already reserved");
  }
  // The primary owns every file exclusively until its final chunk size
  // is known. Startup is serialized by the boot lock during the downgrade.
  void publish(const std::string& key) {
    if (ftruncate(fd_, 0) ||
        pwrite(fd_, key.data(), key.size(), 0) != ssize_t(key.size()) ||
        flock(fd_, LOCK_SH))
      throw std::runtime_error("cannot initialize device lock");
  }
  void join(const std::string& key) {
    char stored[1024]{};
    // An unowned file can contain a previous primary's stale key.
    if (try_exclusive() || flock(fd_, LOCK_SH | LOCK_NB) ||
        pread(fd_, stored, sizeof(stored), 0) != ssize_t(key.size()) ||
        key.compare(0, key.size(), stored, key.size()))
      throw std::runtime_error("SSD or SPDK group belongs to another pool");
  }
  void wait() {
    if (flock(fd_, LOCK_EX))
      throw std::runtime_error("SPDK startup lock failed");
  }

 private:
  int fd_;
};
// The metadata process keeps the pool reserved even between engines.
class Claims {
  std::vector<Claim> files_;

 public:
  void acquire(const Profile& p, const std::string& pool, bool primary) {
    const auto key = primary ? std::string{} : p.identity() + "/" + pool;
    auto claim = [&](const std::string& name) {
      auto& file = files_.emplace_back(name);
      if (!primary)
        file.join(key);
      else if (!file.try_exclusive())
        throw std::runtime_error("SSD or SPDK group already in use");
    };
    claim("group-" + std::to_string(p.shm_id));
    for (auto& addr : p.devices) claim("disk-" + addr);
  }
  void publish(const Profile& p, const std::string& pool) {
    const auto key = p.identity() + "/" + pool;
    for (auto& file : files_) file.publish(key);
  }
};
}  // namespace ckv
