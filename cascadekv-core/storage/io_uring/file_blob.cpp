// SPDX-License-Identifier: Apache-2.0
#include "file_blob.h"
#include "ckv/flight.h"
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <sched.h>
#include <filesystem>
#include <cstdio>
#include <chrono>
#include <string_view>

namespace ckv::file {
namespace {
// Run the installed sibling in a short-lived process. The metadata
// server never acquires a CUDA context. No shell or PATH lookup.
std::string probe(const Profile& cfg) {
  const auto exe = std::filesystem::read_symlink("/proc/self/exe").parent_path()
                   / "ckv-calibrate";
  if (access(exe.c_str(), X_OK))
    throw std::runtime_error("auto_calibrate requires ckv-calibrate beside ckv-meta");
  Fd output(memfd_create("ckv-calibration", MFD_CLOEXEC), "calibration output");
  cpu_set_t cpu;
  CPU_ZERO(&cpu);
  CPU_SET(cfg.cores.front(), &cpu);
  auto pid = fork();
  check(pid, "start ckv-calibrate");
  if (!pid) {
    if (sched_setaffinity(0, sizeof(cpu), &cpu) ||
        dup2(output, STDOUT_FILENO) < 0)
      _exit(126);
    execl(exe.c_str(), "ckv-calibrate", cfg.calibration_input.c_str(),
          static_cast<char*>(nullptr));
    _exit(127);
  }
  int status;
  check(TEMP_FAILURE_RETRY(waitpid(pid, &status, 0)), "wait for ckv-calibrate");
  if (!WIFEXITED(status) || WEXITSTATUS(status))
    throw std::runtime_error("automatic calibration failed, check the visible GPU, "
                             "I/O CPU, scratch mount and ckv-calibrate diagnostics");
  check(lseek(output, 0, SEEK_SET), "rewind calibration");
  return cfg.validate_probe(output);
}

void publish_calibration(int root, const std::string& name, const std::string& record) {
  auto temp = name + ".tmp";
  const char* tmp = temp.c_str();
  Fd fd(openat(root, tmp, O_CREAT | O_EXCL | O_NOFOLLOW | O_WRONLY | O_CLOEXEC,
               0600), "create calibration");
  auto n = TEMP_FAILURE_RETRY(write(fd, record.data(), record.size()));
  if (n != ssize_t(record.size())) throw std::runtime_error("short calibration write");
  check(fdatasync(fd), "sync calibration");
  check(renameat(root, tmp, root, name.c_str()), "publish calibration");
  check(fsync(root), "sync calibration directory");
}

int directory(const std::string& path, bool create) {
  if (create && mkdir(path.c_str(), 0700) == 0) {
    auto parent = std::filesystem::path(path).parent_path();
    Fd p(open(parent.c_str(), O_DIRECTORY | O_CLOEXEC), "parent directory");
    check(fsync(p), "sync parent directory");
  } else if (create && errno != EEXIST)
    check(-1, path);
  return open(path.c_str(), O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
}

// Check the layout marker before publishing measurements to an existing pool.
// The snapshot still validates the model fingerprint independently.
void check_format(int root, const Profile& cfg, bool fresh) {
  constexpr char name[] = "layout.v3";
  const bool marked = cfg.format != Profile::Format::Default;
  if (fresh && !marked) return;
  int flags = O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK;
  Fd fd;
  fd.fd = openat(root, name, flags | (fresh ? O_EXCL | O_CREAT | O_WRONLY : O_RDONLY), 0600);
  if (!marked && fd.fd < 0 && errno == ENOENT) return;
  if (!marked || fd.fd < 0)
    throw std::runtime_error("incompatible pool format: check storage_layout");
  auto id = cfg.storage_identity();
  if (fresh) {
    if (TEMP_FAILURE_RETRY(write(fd, id.data(), id.size())) != ssize_t(id.size()))
      throw std::runtime_error("cannot write layout.v3");
    check(fdatasync(fd), "sync layout.v3");
    check(fsync(root), "sync layout directory");
    return;
  }
  struct stat st{};
  check(fstat(fd, &st), "stat layout.v3");
  std::string saved(id.size(), '\0');
  if (!S_ISREG(st.st_mode) || st.st_uid != geteuid() || st.st_nlink != 1 ||
      st.st_size != off_t(id.size()) ||
      TEMP_FAILURE_RETRY(read(fd, saved.data(), saved.size())) != st.st_size ||
      saved != id)
    throw std::runtime_error("incompatible storage_layout or geometry");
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
  std::string calibration;
  if (owner) {
    check(flock(root, LOCK_EX | LOCK_NB), "pool already open");
    fresh = std::filesystem::is_empty(cfg.storage_path);
    if (!fresh) check_format(root, cfg, false);
    // Marked layouts cache separate calibrations for different sessions.
    if ((fresh || cfg.format != Profile::Format::Default) && !cfg.calibration_input.empty()) {
      std::fprintf(stderr,
          "CascadeKV: no matching offline measurements. Starting automatic "
          "calibration on CPU %d, visible GPU 0 (256 MiB temporary file).\n"
          "CascadeKV: startup waits for calibration. To skip it next time, "
          "prepare a profile offline with ckv-calibrate io.json > io.calibrated.json\n",
          cfg.cores.front());
      const auto start = std::chrono::steady_clock::now();
      calibration = probe(cfg);
      const auto elapsed = std::chrono::steady_clock::now() - start;
      std::fprintf(stderr, "CascadeKV: automatic calibration completed in %.3f s, "
                           "saving calibration for reuse.\n",
                   std::chrono::duration<double>(elapsed).count());
    }
  }
  if (fresh || !owner) check_format(root, cfg, fresh);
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
  const auto stride = cfg.disk_bytes();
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
  if (!calibration.empty()) publish_calibration(root, cfg.calibration_name(), calibration);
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
  const auto total = split_offset(cfg, cfg.shared_reads() ? cfg.capacity : 0);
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
    validate(stage, stage_name, total);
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
