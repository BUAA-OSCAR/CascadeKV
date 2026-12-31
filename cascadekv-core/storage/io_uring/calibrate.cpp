// SPDX-License-Identifier: Apache-2.0
// Offline probe. Only a private scratch file is written, never a device.
#include "ckv/profile.h"
#include "../calibration.h"
#include "probe.h"
#include <liburing.h>
#include <unistd.h>
#include <fcntl.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <filesystem>
#include <string_view>
#include <system_error>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace ckv::calibration;

void require(bool ok, const char* error) {
  if (!ok) throw std::runtime_error(error);
}
void check(int rc, const char* where) {
  if (rc < 0) throw std::system_error(-rc, std::generic_category(), where);
}

struct Scratch {
  int fd;
  explicit Scratch(const fs::path& dir) {
    fd = open(dir.c_str(), O_TMPFILE | O_RDWR | O_DIRECT | O_CLOEXEC, 0600);
    if (fd < 0 && (errno == EOPNOTSUPP || errno == EINVAL || errno == EISDIR)) {
      auto name = (dir / ".ckv-calibrate-XXXXXX").string();
      fd = mkostemp(name.data(), O_DIRECT | O_CLOEXEC);
      if (fd >= 0 && unlink(name.c_str()))
        throw std::system_error(errno, std::generic_category(),
                                "unlink scratch");
    }
    check(fd < 0 ? -errno : 0, "open direct scratch file");
  }
  ~Scratch() { close(fd); }
  void prepare(char* buf) {
    auto* v = reinterpret_cast<uint64_t*>(buf);
    uint64_t x = 0x38a7d0c531ef28bdULL;
    for (size_t i = 0; i < 4 * MiB / sizeof(x); ++i) {
      x ^= x << 13;
      x ^= x >> 7;
      x ^= x << 17;
      v[i] = x;
    }
    for (size_t pos = 0; pos < pool; pos += 4 * MiB) {
      v[0] = pos + 1;
      auto n = pwrite(fd, buf, 4 * MiB, pos);
      check(n < 0 ? -errno : 0, "direct prewrite");
      require(n == 4 * MiB, "short prewrite");
    }
    check(fdatasync(fd) ? -errno : 0, "fdatasync");
  }
};

struct Ring {
  io_uring ring{};
  Ring() { check(io_uring_queue_init(128, &ring, 0), "io_uring setup"); }
  ~Ring() { io_uring_queue_exit(&ring); }
  Sample read(int fd, char* buf, unsigned qd, size_t bytes, double seconds) {
    unsigned sent = 0, done = 0;
    uint64_t cpu = 0;
    auto start = Clock::now();
#ifdef CKV_URING_LEGACY
    std::vector<iovec> vectors(qd);
#endif
    auto submit = [&](unsigned slot) {
      auto t = cpu_ns();
      auto* sqe = io_uring_get_sqe(&ring);
      require(sqe != nullptr, "SQ full");
      auto offset = (sent % (pool / bytes)) * bytes;
#ifdef CKV_URING_LEGACY
      vectors[slot] = {buf + slot * bytes, bytes};
      io_uring_prep_readv(sqe, fd, &vectors[slot], 1, offset);
#else
      io_uring_prep_read(sqe, fd, buf + slot * bytes, bytes, offset);
#endif
      sqe->user_data = slot;
      int rc = io_uring_submit(&ring);
      check(rc, "io_uring_submit");
      require(rc == 1, "short submission");
      ++sent;
      cpu += cpu_ns() - t;
    };
    for (unsigned i = 0; i < qd; ++i) submit(i);
    bool refill = true;
    while (done < sent) {
      io_uring_cqe* cqe;
      int rc = io_uring_peek_cqe(&ring, &cqe);
      if (rc == -EAGAIN || rc == -EINTR) continue;
      check(rc, "CQ polling");
      auto t = cpu_ns();
      check(cqe->res, "direct read");
      require(size_t(cqe->res) == bytes, "short read");
      auto slot = cqe->user_data;
      io_uring_cqe_seen(&ring, cqe);
      ++done;
      cpu += cpu_ns() - t;
      if (refill && elapsed(start) >= seconds) refill = false;
      if (refill) submit(slot);
    }
    double duration = elapsed(start);
    // Count only this scan's completed reads, including the final drain.
    return {double(done) * bytes / GiB / duration, double(cpu) / done / 1e3};
  }
};

ckv::ChunkSizingInputs probe(Scratch& scratch, size_t block, unsigned qd,
                             const Options& options) {
  // The shared sizing format treats the entire file path as one endpoint.
  // For small KV blocks use the largest aligned power of two that fits.
  size_t first = 32 * 1024;
  while (first > block && first > 4096) first /= 2;
  std::fprintf(stderr, "ckv-calibrate: aggregate O_DIRECT file reads from %zu KiB\n",
               first / 1024);
  Plan plan(first, 1, block, qd, options);
  ckv::DeviceProbe g;
  g.init(options.gpu, plan.staging(), plan.reference);
  require(uintptr_t(g.host) % 4096 == 0, "unaligned pinned memory");
  auto* buf = static_cast<char*>(g.host);
  scratch.prepare(buf);
  auto h2d = g.measure(plan.reference);
  Ring ring;
  return measure(plan, h2d, [&](size_t bytes, double seconds) {
    return ring.read(scratch.fd, buf, qd, bytes, seconds);
  });
}
}  // namespace

int main(int argc, char** argv) try {
  auto start = Clock::now();
  if (argc < 2 || std::string(argv[1]) == "--help") {
    fprintf(stderr,
            "Usage: ckv-calibrate INPUT.json [--gpu 0] [--rounds 5] "
            "[--threshold 0.95] [--control-kib N]\n"
            "Writes calibration.json to stdout. Use an idle GPU and "
            "256 MiB of free scratch space. Never redirect over INPUT.\n");
    return argc < 2 ? 2 : 0;
  }
  ckv::Json root(json_object_from_file(argv[1]), json_object_put);
  require(json_object_is_type(root.get(), json_type_object),
          "invalid input JSON");
  ckv::Config cfg{root.get()}, io = cfg;
  fs::path dir;
  if (cfg.has("io")) {
    io = {cfg.field("io", json_type_object)};
    dir = cfg.text("scratch_mount");
    if (cfg.has("scratch_subdir")) dir /= cfg.text("scratch_subdir");
  } else {
    dir = io.text("storage_path");
    if (!fs::exists(dir)) dir = dir.parent_path();
  }
  require(
      dir.is_absolute() && fs::canonical(dir) != "/" && fs::is_directory(dir),
      "need an existing scratch directory");
  require(std::string_view(io.text("backend")) == "io_uring",
          "expected io_uring");
  const auto qd = io.has("read_qd") ? io.number("read_qd", ckv::Profile::max_qd)
                                    : ckv::Profile::default_qd;
  ckv::Profile profile{};
  profile.resolve_kv(io);
  const auto block = profile.block_bytes;
  auto opts = options(argc, argv);
  Scratch scratch(dir);
  auto p = probe(scratch, block, qd, opts);
  output(block, p, start);
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "ckv-calibrate: %s\n", e.what());
  return 1;
}
