// SPDX-License-Identifier: Apache-2.0
#include "file_blob.h"
#include <fcntl.h>
#include <linux/magic.h>
#include <sys/random.h>
#include <sys/vfs.h>
#include <string_view>

namespace ckv::file {
namespace {
std::string uuid_v4() {
  unsigned char bytes[16];
  if (TEMP_FAILURE_RETRY(getrandom(bytes, sizeof(bytes), 0)) != sizeof(bytes))
    throw std::runtime_error("cannot generate pool UUID");
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  constexpr char hex[] = "0123456789abcdef";
  std::string id;
  for (unsigned i = 0; i < sizeof(bytes); ++i) {
    if (i == 4 || i == 6 || i == 8 || i == 10) id += '-';
    id += hex[bytes[i] >> 4];
    id += hex[bytes[i] & 15];
  }
  return id;
}

bool valid_uuid(std::string_view s) {
  if (s.size() != 36 || s[14] != '4' ||
      std::string_view("89ab").find(s[19]) == s.npos)
    return false;
  for (unsigned i = 0; i < s.size(); ++i) {
    if (i == 8 || i == 13 || i == 18 || i == 23) {
      if (s[i] != '-') return false;
    } else if (std::string_view("0123456789abcdef").find(s[i]) == s.npos) {
      return false;
    }
  }
  return true;
}
}  // namespace

PoolFiles::PoolFiles(int root, Profile& cfg) {
  struct statfs fs{};
  check(fstatfs(root, &fs), "identify pool filesystem");
  cfg.nfs = fs.f_type == NFS_SUPER_MAGIC;
  struct stat st{};
  check(fstat(root, &st), "stat pool directory");
  if (!S_ISDIR(st.st_mode)) throw std::runtime_error("expected pool directory");
  device = st.st_dev;
}

void PoolFiles::directory(int fd) const {
  struct stat st{};
  check(fstat(fd, &st), "stat pool directory");
  if (!S_ISDIR(st.st_mode) || st.st_dev != device)
    throw std::runtime_error("expected directory on the pool filesystem");
}

// Access is governed by the filesystem, including ACLs and server UID mapping.
struct stat PoolFiles::regular(int fd, const char* label) const {
  struct stat st{};
  check(fstat(fd, &st), label);
  validate(st, label);
  return st;
}

void PoolFiles::validate(const struct stat& st, const char* label) const {
  if (!S_ISREG(st.st_mode) || st.st_dev != device || st.st_nlink != 1)
    throw std::runtime_error(std::string("unsafe pool file: ") + label +
                             " (check file type, filesystem and link count)");
}

void PoolFiles::read_layout(int root, Profile& cfg, bool required) const {
  Fd fd;
  fd.fd = openat(root, "layout", O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
  if (fd.fd < 0 && errno == ENOENT) {
    if (!required) return;
    throw std::runtime_error("missing pool layout marker; use a new empty storage_path");
  }
  check(fd, "open pool layout marker");
  auto st = regular(fd, "layout");
  if (st.st_size <= 0 || st.st_size > 8192)
    throw std::runtime_error("invalid pool layout length");
  std::string saved(st.st_size, 0);
  if (TEMP_FAILURE_RETRY(read(fd, saved.data(), saved.size())) != st.st_size)
    throw std::runtime_error("short read of pool layout");

  // Old markers end in an absolute path. Never silently re-key their snapshots.
  auto previous = cfg.pool_uuid;
  cfg.pool_uuid.clear();
  if (saved != cfg.storage_identity()) {
    auto pos = saved.rfind("/uuid:");
    if (pos == saved.npos || !valid_uuid(std::string_view(saved).substr(pos + 6)))
      throw std::runtime_error("incompatible KV geometry or pool layout (legacy pools require the original path)");
    cfg.pool_uuid = saved.substr(pos + 6);
    if (saved != cfg.storage_identity())
      throw std::runtime_error("incompatible KV geometry or pool layout");
  }
  if (!previous.empty() && previous != cfg.pool_uuid)
    throw std::runtime_error("pool UUID changed while opening");
}

void PoolFiles::create_layout(int root, Profile& cfg) const {
  cfg.pool_uuid = uuid_v4();
  const auto id = cfg.storage_identity();
  Fd fd(openat(root, "layout", O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC |
               O_NOFOLLOW, 0600), "create pool layout");
  regular(fd, "layout");
  if (TEMP_FAILURE_RETRY(write(fd, id.data(), id.size())) != ssize_t(id.size()))
    throw std::runtime_error("cannot write layout");
  check(fdatasync(fd), "sync layout");
  check(fsync(root), "sync layout directory");
}
}  // namespace ckv::file
