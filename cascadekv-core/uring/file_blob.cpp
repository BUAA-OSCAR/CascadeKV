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
uint64_t stage_bytes(const Profile& cfg) {
  auto stride = cfg.slot_bytes();
  return stage_count(cfg.capacity, cfg.block_bytes, cfg.shards()) * stride *
         cfg.shards();
}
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
  int rc = posix_fallocate(fd, 0, bytes);
  if (rc)
    throw std::system_error(rc, std::generic_category(),
                            "preallocate data blob");
  check(fdatasync(fd), "sync new blob");
}
void validate(int fd, const std::string& path, uint64_t length) {
  struct stat st {};
  check(fstat(fd, &st), path);
  if (!S_ISREG(st.st_mode) || st.st_nlink != 1 || st.st_uid != geteuid() ||
      uint64_t(st.st_size) != length)
    throw std::runtime_error("unexpected file geometry or ownership: " + path);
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
}  // namespace

Pool::Pool(const Profile& cfg, const std::string& name, bool owner)
    : root(directory(cfg.storage_path, owner), cfg.storage_path) {
  if (name.empty() || name.size() > 128 || name.find('/') != std::string::npos)
    throw std::invalid_argument("bad pool name");
  if (owner) {
    check(flock(root, LOCK_EX | LOCK_NB), "pool already open");
    fresh = std::filesystem::is_empty(cfg.storage_path);
  }
  auto path = cfg.storage_path + "/data";
  data.fd = directory(path, fresh);
  check(data, path);
  struct stat key {};
  check(fstat(root, &key), "identify pool");
  stage_name = "/ckv-uring-" + std::to_string(geteuid()) + "-" +
               std::to_string(key.st_dev) + "-" + std::to_string(key.st_ino);
  // Do not recover over a still-running worker from a previous owner.
  if (owner)
    check(flock(data, LOCK_EX | LOCK_NB), "pool still has live workers");
  if (!owner) check(flock(data, LOCK_SH | LOCK_NB), "pool is being recovered");
  const auto stride = cfg.slot_bytes();
  const auto per_file = blocks_per_blob(stride);
  auto remaining = cfg.extent_count();
  for (uint64_t i = 0; remaining; ++i) {
    const auto blocks = std::min(remaining, per_file);
    const auto bytes = blocks * stride;
    char file[64];
    snprintf(file, sizeof(file), "blob_%06lu.dat", i);
    auto flags = O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_DIRECT;
    if (fresh) flags |= O_CREAT | O_EXCL;
    files.emplace_back(openat(data, file, flags, 0600), file);
    if (fresh) allocate(files.back(), bytes);
    validate(files.back(), file, bytes);
    validate_direct(files.back(), file);
    remaining -= blocks;
  }
  if (fresh) check(fsync(data), "sync blob directory");
  // Probe DIO on hosts with older statx headers. Metadata and workers
  // use the same 4 KiB address and offset alignment.
  if (owner) {
    alignas(4096) char probe[4096];
    auto n = TEMP_FAILURE_RETRY(pread(files.front(), probe, sizeof(probe), 0));
    if (n != ssize_t(sizeof(probe)))
      throw std::runtime_error("4 KiB O_DIRECT probe failed");
  }
  // A stable, pool-specific name lets the next exclusive metadata owner
  // reclaim staging after a crash. The extra page fences stale clients.
  const auto length = stage_bytes(cfg);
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
      rc = posix_fallocate(stage, 0, length + 4096);
    } while (rc == EINTR);
    if (rc) {
      shm_unlink(stage_name.c_str());
      throw std::system_error(rc, std::generic_category(),
                              "reserve shared staging");
    }
    if (pwrite(stage, name.c_str(), name.size() + 1, length) !=
        ssize_t(name.size() + 1))
      throw std::runtime_error("cannot publish stage owner");
    check(flock(data, LOCK_SH | LOCK_NB), "publish file pool");
    created_stage = true;
  } else {
    validate(stage, stage_name, length + 4096);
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
