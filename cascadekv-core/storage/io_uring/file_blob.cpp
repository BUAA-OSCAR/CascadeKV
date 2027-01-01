// SPDX-License-Identifier: Apache-2.0
#include "file_blob.h"
#include "ckv/flight.h"
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <filesystem>
#include <cstdio>
#include <string_view>

namespace ckv::file {
namespace {
int directory(const std::string& path, bool create) {
  if (create && mkdir(path.c_str(), 0700) == 0) {
    auto parent = std::filesystem::path(path).parent_path();
    Fd p(open(parent.c_str(), O_DIRECTORY | O_CLOEXEC), "parent directory");
    check(fsync(p), "sync parent directory");
  } else if (create && errno != EEXIST)
    check(-1, path);
  return open(path.c_str(), O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
}

void allocate(int fd, uint64_t bytes) {
  // Some filesystems can size a direct-I/O file but cannot reserve extents.
  // Only unsupported operations may defer allocation to the first write.
  if (TEMP_FAILURE_RETRY(fallocate(fd, 0, 0, bytes)) < 0) {
    if (errno != EOPNOTSUPP && errno != ENOSYS)
      throw std::system_error(errno, std::generic_category(), "preallocate data blob");
    check(TEMP_FAILURE_RETRY(ftruncate(fd, bytes)), "size data blob");
  }
  check(fdatasync(fd), "sync new blob");
}

void validate_direct(int fd, const std::string& path) {
#ifdef STATX_DIOALIGN
  struct statx x {};
  if (!statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &x) &&
      (x.stx_mask & STATX_DIOALIGN) &&
      (!x.stx_dio_mem_align || !x.stx_dio_offset_align ||
       4096 % x.stx_dio_mem_align || 4096 % x.stx_dio_offset_align))
    throw std::runtime_error("unsupported O_DIRECT alignment: " + path);
#else
  (void)fd;
  (void)path;
#endif
}
std::string blob_name(size_t index) {
  char file[64];
  snprintf(file, sizeof(file), "blob_%06zu.dat", index);
  return file;
}
constexpr int blob_flags = O_CLOEXEC | O_NOFOLLOW | O_DIRECT | O_NONBLOCK;
}  // namespace

void Pool::ensure_blob(size_t index, Fd& active) const {
  const auto& expected = blobs.at(index);
  auto name = blob_name(index);
  auto flags = blob_flags | (read_only ? O_RDONLY : O_RDWR);
  Fd fd;
  struct stat st{};
  if (active < 0) {
    fd = Fd(openat(data, name.c_str(), flags), name);
    st = access.regular(fd, name.c_str());
  } else {
    // The open descriptor alone cannot reveal a replaced directory entry.
    check(fstatat(data, name.c_str(), &st, AT_SYMLINK_NOFOLLOW), name);
    access.validate(st, name.c_str());
  }
  if (st.st_ino != expected.inode || uint64_t(st.st_size) != expected.bytes)
    throw std::runtime_error("changed data blob: " + name);
  if (active >= 0) return;
  validate_direct(fd, name);
  // O_NONBLOCK protects openat against a substituted FIFO. Once verified,
  // clear it so io_uring can retry direct I/O on kernels such as Linux 5.15.
  check(fcntl(fd, F_SETFL, flags & ~O_NONBLOCK), name);
  active = std::move(fd);
}

Pool::Pool(Profile& cfg, const std::string& name, bool owner, PoolMode mode)
    : root(directory(cfg.storage_path, owner && mode != PoolMode::Inspect),
           cfg.storage_path),
      access(root, cfg), read_only(mode == PoolMode::Inspect) {
  if (name.empty() || name.size() > 128 || name.find('/') != std::string::npos)
    throw std::invalid_argument("bad pool name");
  if (owner) {
    check(flock(root, LOCK_EX | LOCK_NB), "pool already open");
    fresh = std::filesystem::is_empty(cfg.storage_path);
    if (fresh && mode == PoolMode::Inspect)
      throw std::runtime_error("empty source directory");
    if (!fresh && mode == PoolMode::Create)
      throw std::runtime_error("refusing to replace an existing pool");
    if (!fresh) access.read_layout(root, cfg, true);
  }
  if (fresh) access.create_layout(root, cfg);
  if (!owner) access.read_layout(root, cfg, true);
  auto path = cfg.storage_path + "/data";
  data.fd = directory(path, fresh);
  check(data, path);
  access.directory(data);
  struct stat key {};
  check(fstat(root, &key), "identify pool");
  stage_name = "/ckv-uring-" + std::to_string(geteuid()) + "-" +
               std::to_string(key.st_dev) + "-" + std::to_string(key.st_ino);
  // Do not recover over a still-running worker from a previous owner.
  if (owner)
    check(flock(data, LOCK_EX | LOCK_NB), "pool still has live workers");
  if (!owner) check(flock(data, LOCK_SH | LOCK_NB), "pool is being recovered");
  const auto stride = cfg.disk_bytes();
  const auto per_file = blocks_per_blob(stride);
  auto remaining = cfg.extent_count();
  for (uint64_t i = 0; remaining; ++i) {
    const auto blocks = std::min(remaining, per_file);
    const auto bytes = blocks * stride;
    auto file = blob_name(i);
    struct stat st{};
    if (fresh) {
      Fd fd(openat(data, file.c_str(), blob_flags | O_RDWR | O_CREAT | O_EXCL,
                   0600), file);
      allocate(fd, bytes);
      st = access.regular(fd, file.c_str());
      validate_direct(fd, file);
    } else {
      // Validate the directory without opening every blob at startup.
      check(fstatat(data, file.c_str(), &st, AT_SYMLINK_NOFOLLOW), file);
      access.validate(st, file.c_str());
    }
    if (uint64_t(st.st_size) != bytes)
      throw std::runtime_error("unexpected blob length: " + file);
    blobs.push_back({st.st_ino, bytes});
    remaining -= blocks;
  }
  if (fresh) check(fsync(data), "sync blob directory");
  // Offline tools retain the exclusive locks and do not need worker staging.
  if (mode != PoolMode::Live) return;
  // Probe DIO on hosts with older statx headers. Metadata and workers
  // use the same 4 KiB address and offset alignment.
  if (owner) {
    alignas(4096) char probe[4096];
    auto fd = open_blob(0);
    auto n = TEMP_FAILURE_RETRY(pread(fd, probe, sizeof(probe), 0));
    if (n != ssize_t(sizeof(probe)))
      throw std::runtime_error("4 KiB O_DIRECT probe failed");
  }
  // A stable, pool-specific name lets the next exclusive metadata owner
  // reclaim staging after a crash. The extra page fences stale clients.
  const auto length = cfg.write_bytes();
  const auto total = split_offset(
      cfg, cfg.staging.mode == ReadMode::Mapped ? cfg.capacity : 0);
  auto flags = O_RDWR | (owner ? O_CREAT : 0);
  stage.fd = shm_open(stage_name.c_str(), flags, 0600);
  check(stage.fd, "open shared staging");
  if (owner) {
    struct stat st {};
    check(fstat(stage, &st), "stat shared staging");
    if (!S_ISREG(st.st_mode) || st.st_uid != geteuid() || st.st_nlink != 1)
      throw std::runtime_error("unsafe shared staging");
    check(ftruncate(stage, 0), "reset orphan staging");
    int rc;
    do {
      rc = posix_fallocate(stage, 0, split_offset(cfg, 0));
    } while (rc == EINTR);
    if (rc) {
      shm_unlink(stage_name.c_str());
      throw std::system_error(rc, std::generic_category(),
                              "reserve shared staging");
    }
    check(ftruncate(stage, total), "size sparse read windows");
    if (pwrite(stage, name.c_str(), name.size() + 1, length) !=
        ssize_t(name.size() + 1))
      throw std::runtime_error("cannot publish stage owner");
    check(flock(data, LOCK_SH | LOCK_NB), "publish file pool");
    created_stage = true;
  } else {
    struct stat st{};
    check(fstat(stage, &st), stage_name);
    if (!S_ISREG(st.st_mode) || st.st_nlink != 1 || st.st_uid != geteuid() ||
        uint64_t(st.st_size) != total)
      throw std::runtime_error("invalid shared staging");
    char token[129]{};
    if (pread(stage, token, sizeof(token), length) != ssize_t(sizeof(token)) ||
        std::string_view(token, name.size() + 1) !=
            std::string_view(name.c_str(), name.size() + 1))
      throw std::runtime_error("stale staging epoch");
  }
}
Pool::~Pool() {
  if (created_stage) shm_unlink(stage_name.c_str());
}
}  // namespace ckv::file
