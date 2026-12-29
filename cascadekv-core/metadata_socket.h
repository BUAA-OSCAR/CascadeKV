// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "wire.h"
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>

namespace ckv {
// Hold the same lock inode across restarts. Never unlink the lock file:
// a second opener could otherwise acquire a different lock on the same path.
class MetadataSocket {
  static void check(int rc, const char* what) {
    if (rc < 0) throw std::system_error(errno, std::generic_category(), what);
  }
  struct Fd {
    int value;
    Fd(int fd, const char* what) : value(fd) { check(fd, what); }
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    ~Fd() { close(value); }
  };
  const sockaddr_un addr;
  const std::string name, lock_name, lock_path;
  std::string previous;
  Fd dir, lock;
  struct stat locked{}, bound{};
  bool owns_path = false;
  static constexpr char tag[] = "ckv-meta-v1 ";

  static std::string identity(const struct stat& st) {
    // ctime also distinguishes a replacement that reuses the inode number.
    return tag + std::to_string(st.st_dev) + " " + std::to_string(st.st_ino) +
           " " + std::to_string(st.st_ctim.tv_sec) + " " +
           std::to_string(st.st_ctim.tv_nsec) + "\n";
  }
  bool same_lock() const {
    // bind/connect use the absolute path. Make sure it still reaches the
    // lock held in the directory pinned for fstatat/unlinkat.
    struct stat st{};
    return !lstat(lock_path.c_str(), &st) && st.st_dev == locked.st_dev &&
           st.st_ino == locked.st_ino && st.st_nlink == 1 &&
           st.st_uid == geteuid() && (st.st_mode & 0777) == 0600;
  }
  bool socket_stat(struct stat& st) const {
    return !fstatat(dir.value, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) &&
           S_ISSOCK(st.st_mode) && st.st_uid == geteuid() && st.st_nlink == 1;
  }
  bool matches(const struct stat& expected) const {
    struct stat st{};
    return same_lock() && socket_stat(st) && st.st_dev == expected.st_dev &&
           st.st_ino == expected.st_ino &&
           st.st_ctim.tv_sec == expected.st_ctim.tv_sec &&
           st.st_ctim.tv_nsec == expected.st_ctim.tv_nsec;
  }
  void save(const std::string& record) {
    auto n = pwrite(lock.value, record.data(), record.size(), 0);
    check(n, "write metadata socket lock");
    if (size_t(n) != record.size())
      throw std::runtime_error("short metadata socket lock write");
    check(ftruncate(lock.value, n), "truncate metadata socket lock");
  }
  void recover() {
    struct stat parent{}, old{};
    check(fstat(dir.value, &parent), "stat metadata socket directory");
    if (parent.st_uid != geteuid() || (parent.st_mode & 0077) ||
        !socket_stat(old) || previous != identity(old))
      throw std::runtime_error(
          "refusing to remove unverified metadata socket (check ownership, "
          "private directory and .lock record)");
    Fd probe(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0),
             "create metadata socket probe");
    const int rc = connect(
        probe.value, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
    if (rc == 0 || errno != ECONNREFUSED)
      throw std::runtime_error("metadata socket is live or probe inconclusive");
    check(fstat(dir.value, &parent), "recheck metadata socket directory");
    if (parent.st_uid != geteuid() || (parent.st_mode & 0077) || !matches(old))
      throw std::runtime_error("metadata socket changed during probe");
    check(unlinkat(dir.value, name.c_str(), 0), "remove stale metadata socket");
    std::fprintf(stderr, "CascadeKV removed stale metadata socket %s\n",
                 addr.sun_path);
  }

 public:
  explicit MetadataSocket(const std::filesystem::path& path)
      : addr(address(path.string())),
        name(path.filename().string()),
        lock_name(name + ".lock"),
        lock_path(path.string() + ".lock"),
        dir(open(path.parent_path().c_str(), O_DIRECTORY | O_CLOEXEC | O_PATH),
            "open metadata socket directory"),
        lock(openat(dir.value, lock_name.c_str(),
                    O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK,
                    0600),
             "open metadata socket lock") {
    check(fstat(lock.value, &locked), "stat metadata socket lock");
    if (!S_ISREG(locked.st_mode) || !same_lock())
      throw std::runtime_error("unsafe metadata socket lock");
    check(flock(lock.value, LOCK_EX | LOCK_NB), "lock metadata socket");
    char buf[128];
    auto n = pread(lock.value, buf, sizeof(buf), 0);
    check(n, "read metadata socket lock");
    previous.assign(buf, n);
    if (n && (previous.find(tag) != 0 || size_t(n) == sizeof(buf)))
      throw std::runtime_error("unrecognized metadata socket lock");
  }
  void listen_on(int fd) {
    auto sa = reinterpret_cast<const sockaddr*>(&addr);
    if (!same_lock()) throw std::runtime_error("metadata socket lock changed");
    int rc = bind(fd, sa, sizeof(addr));
    if (rc < 0) {
      if (errno != EADDRINUSE) check(rc, "bind metadata socket");
      recover();
      check(bind(fd, sa, sizeof(addr)), "rebind metadata socket");
    }
    if (!same_lock() || !socket_stat(bound))
      throw std::runtime_error("cannot identify bound metadata socket");
    owns_path = true;
    save(identity(bound));
    check(listen(fd, 128), "listen on metadata socket");
  }
  ~MetadataSocket() {
    if (owns_path && matches(bound) && unlinkat(dir.value, name.c_str(), 0))
      std::perror("unlink metadata socket");
  }
};
}  // namespace ckv
