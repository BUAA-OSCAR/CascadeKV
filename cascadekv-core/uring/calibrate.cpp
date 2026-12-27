// SPDX-License-Identifier: Apache-2.0
// Offline probe. Only a private scratch file is written, never a device.
#include "paper_chunk.h"
#include <cuda_runtime_api.h>
#include <json-c/json.h>
#include <liburing.h>
#include <linux/btrfs.h>
#include <linux/magic.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <fcntl.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <system_error>

namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Json = std::unique_ptr<json_object, decltype(&json_object_put)>;
constexpr size_t MiB = 1ull << 20, pool = 256 * MiB;
constexpr double GiB = 1ull << 30;

void require(bool ok, const char* error) {
  if (!ok) throw std::runtime_error(error);
}
void cuda_ok(cudaError_t rc) {
  if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void check(int rc, const char* where) {
  if (rc < 0) throw std::system_error(-rc, std::generic_category(), where);
}
double elapsed(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}
uint64_t cpu_ns() {
  timespec t{};
  check(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) ? -errno : 0, "clock");
  return t.tv_sec * 1000000000ull + t.tv_nsec;
}
template <typename T>
T value(const fs::path& path) {
  T v;
  if (!(std::ifstream(path) >> v))
    throw std::runtime_error("cannot read " + path.string());
  return v;
}

fs::path backing_device(int fd) {
  struct stat s{};
  check(fstat(fd, &s) ? -errno : 0, "fstat");
  if (major(s.st_dev) != 0)
    return fs::canonical(fs::path("/sys/dev/block") /
                         (std::to_string(major(s.st_dev)) + ":" +
                          std::to_string(minor(s.st_dev))));

  // Btrfs gives each subvolume an anonymous device number. Resolve the
  // filesystem UUID to its single backing device before inspecting MD.
  struct statfs type{};
  check(fstatfs(fd, &type) ? -errno : 0, "fstatfs");
  require(type.f_type == BTRFS_SUPER_MAGIC, "unsupported anonymous filesystem");
  struct btrfs_ioctl_fs_info_args info{};
  check(ioctl(fd, BTRFS_IOC_FS_INFO, &info) ? -errno : 0, "BTRFS_IOC_FS_INFO");
  require(info.num_devices == 1, "calibration requires single-device Btrfs");
  constexpr char hex[] = "0123456789abcdef";
  std::string id;
  for (size_t i = 0; i < sizeof(info.fsid); ++i) {
    if (i == 4 || i == 6 || i == 8 || i == 10) id += '-';
    id += hex[info.fsid[i] >> 4];
    id += hex[info.fsid[i] & 15];
  }
  fs::path dev;
  for (const auto& entry : fs::directory_iterator(
           fs::path("/sys/fs/btrfs") / id / "devices")) {
    require(dev.empty(), "expected one Btrfs backing device");
    dev = fs::canonical(entry.path());
  }
  require(!dev.empty(), "missing Btrfs backing device");
  return dev;
}

struct Layout {
  size_t stripe = 4096;
  size_t members = 0;
  void add(const fs::path& disk) {
    auto base = fs::exists(disk / "partition") ? disk.parent_path() : disk;
    require(fs::is_empty(base / "slaves") && fs::exists(base / "device") &&
                !value<int>(base / "queue/rotational"),
            "expected a direct SSD or Linux MD RAID0 of SSDs");
    ++members;
  }
  explicit Layout(int fd) {
    auto dev = backing_device(fd);
    auto md = (fs::exists(dev / "partition") ? dev.parent_path() : dev) / "md";
    if (!fs::exists(md)) {
      add(dev);
      return;
    }
    require(value<std::string>(md / "level") == "raid0", "expected RAID0");
    stripe = value<size_t>(md / "chunk_size");
    auto n = value<size_t>(md / "raid_disks");
    require(n && n <= 128 && stripe && stripe % 4096 == 0 &&
                stripe <= 8 * MiB / n, "unsupported stripe geometry");
    for (size_t i = 0; i < n; ++i) {
      auto slot = md / ("rd" + std::to_string(i));
      require(value<uint64_t>(slot / "size") == value<uint64_t>(md / "rd0/size"),
              "unequal RAID0 zones need a manual profile");
      add(fs::canonical(slot / "block"));
    }
  }
};

struct Scratch {
  int fd;
  explicit Scratch(const fs::path& dir) {
    fd = open(dir.c_str(), O_TMPFILE | O_RDWR | O_DIRECT | O_CLOEXEC, 0600);
    if (fd < 0 && (errno == EOPNOTSUPP || errno == EINVAL || errno == EISDIR)) {
      auto name = (dir / ".ckv-calibrate-XXXXXX").string();
      fd = mkostemp(name.data(), O_DIRECT | O_CLOEXEC);
      if (fd >= 0 && unlink(name.c_str()))
        throw std::system_error(errno, std::generic_category(), "unlink scratch");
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
  struct Sample {
    double bandwidth, issue_us;
  };
  Sample read(int fd, char* buf, unsigned qd, size_t bytes, double seconds) {
    unsigned sent = 0, done = 0;
    uint64_t cpu = 0;
    auto start = Clock::now();
    auto submit = [&](unsigned slot) {
      auto t = cpu_ns();
      auto* sqe = io_uring_get_sqe(&ring);
      require(sqe != nullptr, "SQ full");
      io_uring_prep_read(sqe, fd, buf + slot * bytes, bytes,
                         (sent % (pool / bytes)) * bytes);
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

double mean(const std::vector<double>& values) {
  return std::accumulate(values.begin(), values.end(), 0.0) / values.size();
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.at(v.size() / 2);
}

struct Gpu {
  void* device = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t begin = nullptr, end = nullptr;
  void* host = nullptr;

  void init(int ordinal, size_t bytes, size_t reference) {
    cuda_ok(cudaSetDevice(ordinal));
    cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cuda_ok(cudaEventCreate(&begin));
    cuda_ok(cudaEventCreate(&end));
    cuda_ok(cudaMalloc(&device, std::max(4 * MiB, reference)));
    cuda_ok(cudaMallocHost(&host, bytes));
    require(uintptr_t(host) % 4096 == 0, "unaligned pinned memory");
  }
  ~Gpu() {
    if (stream) cudaStreamSynchronize(stream);
    if (device) cudaFree(device);
    if (host) cudaFreeHost(host);
    if (begin) cudaEventDestroy(begin);
    if (end) cudaEventDestroy(end);
    if (stream) cudaStreamDestroy(stream);
  }
  std::pair<double, double> measure(size_t reference) {
    std::vector<double> rates, issue;
    for (int i = 0; i < 9; ++i) {
      cuda_ok(cudaEventRecord(begin, stream));
      for (int j = 0; j < 16; ++j)
        cuda_ok(cudaMemcpyAsync(device, host, 4 * MiB, cudaMemcpyHostToDevice,
                                stream));
      cuda_ok(cudaEventRecord(end, stream));
      cuda_ok(cudaEventSynchronize(end));
      float ms;
      cuda_ok(cudaEventElapsedTime(&ms, begin, end));
      auto start = cpu_ns();
      for (int j = 0; j < 16; ++j)
        cuda_ok(cudaMemcpyAsync(device, host, reference, cudaMemcpyHostToDevice,
                                stream));
      auto cpu = cpu_ns() - start;
      cuda_ok(cudaStreamSynchronize(stream));
      if (i >= 2) {
        rates.push_back(64 * MiB / GiB * 1000 / ms);
        issue.push_back(double(cpu) / 16000);
      }
    }
    return {mean(rates), mean(issue)};
  }
};

ckv::PaperInputs probe(Scratch& scratch, int gpu, unsigned qd, double threshold,
                       size_t reference, int rounds) {
  Layout layout(scratch.fd);
  const size_t n = layout.members;
  const auto width = layout.stripe * n;
  const auto cap = std::min(8 * MiB, pool / qd);
  require(width <= cap, "stripe * QD exceeds 256 MiB");
  std::vector<size_t> sizes;
  for (auto b = width; b <= cap; b *= 2) sizes.push_back(b);
  require(sizes.size() >= 2, "need at least two sizes; reduce QD");
  fprintf(stderr, "members=%zu stripe_KiB=%zu qd=%u threshold=%.3f\n",
          n, layout.stripe / 1024, qd, threshold);
  if (!reference) reference = width;
  require(reference <= cap && reference % 4096 == 0,
          "control size must be 4 KiB aligned and fit the probe buffer at this QD");
  fprintf(stderr, "control reference=%zu KiB\n", reference / 1024);
  Gpu g;
  g.init(gpu, std::max(4 * MiB, std::max(sizes.back(), reference) * qd), reference);
  auto* buf = static_cast<char*>(g.host);
  scratch.prepare(buf);
  fprintf(stderr, "ckv-calibrate: measuring H2D and control (7 samples each)\n");
  auto h2d = g.measure(reference);
  std::vector<double> clock;
  for (int i = 0; i < 501; ++i) {
    auto a = cpu_ns();
    clock.push_back((cpu_ns() - a) / 1e3);
  }
  Ring ring;
  ring.read(scratch.fd, buf, qd, sizes.front(), .025);
  // Hold control I/O size fixed. Otherwise a small bandwidth variation
  // around the Dseq threshold changes the cost of pinning pages in Linux.
  std::vector<double> control;
  for (int i = 0; i < 7; ++i)
    control.push_back(ring.read(scratch.fd, buf, qd, reference, .015).issue_us);
  std::vector<double> samples(sizes.size());
  for (int pass = 0; pass < rounds; ++pass) {
    fprintf(stderr, "ckv-calibrate: SSD round %d/%d (KiB=GiB/s)", pass + 1, rounds);
    for (size_t j = 0; j < sizes.size(); ++j) {
      const auto i = pass % 2 ? sizes.size() - 1 - j : j;
      const auto r = ring.read(scratch.fd, buf, qd, sizes[i], .032);
      fprintf(stderr, " %zu=%.4f", sizes[i] / 1024, r.bandwidth);
      samples[i] += r.bandwidth;
    }
    fprintf(stderr, "\n");
  }
  for (size_t i = 0; i < sizes.size(); ++i) {
    samples[i] /= rounds;
    fprintf(stderr, "%5zu KiB: %6.2f GiB/s aggregate mean\n",
            sizes[i] / 1024, samples[i]);
  }
  const auto window = ckv::sequential_window(samples, threshold);
  const auto lower = sizes[window.first] / 1024;
  const auto upper = sizes[window.last] / 1024;
  double timer = median(clock);
  double io = mean(control) - 2 * timer;
  double copy = h2d.second - timer / 16;
  require(io > 0 && copy > 0, "unstable CPU clock; retry");
  fprintf(stderr, "SSD=%.3f H2D=%.3f GiB/s Dseq=%zu..%zu KiB/SSD "
                  "Tctrl=%.3f+%.3f us\n",
          window.peak, h2d.first, lower / n, upper / n, io, copy);
  fprintf(stderr, "Qualified I/O range=%zu..%zu KiB (%.1f%% of peak)\n",
          lower, upper, threshold * 100);
  return {window.peak, h2d.first, io + copy, lower / n, n,
          layout.stripe / 1024, upper / n};
}
int64_t integer(json_object* obj, const char* key, int64_t fallback) {
  json_object* v;
  if (!json_object_object_get_ex(obj, key, &v)) return fallback;
  require(json_object_is_type(v, json_type_int), key);
  return json_object_get_int64(v);
}
std::string str(json_object* obj, const char* key) {
  json_object* v = json_object_object_get(obj, key);
  require(json_object_is_type(v, json_type_string), key);
  return json_object_get_string(v);
}
}  // namespace

int main(int argc, char** argv) try {
  auto start = Clock::now();
  if (argc < 2 || std::string(argv[1]) == "--help") {
    fprintf(stderr, "Usage: ckv-calibrate INPUT.json [--gpu 0] [--rounds 5] [--threshold 0.95] [--control-kib N]\n"
                    "Writes a calibrated copy to stdout. Use an idle GPU and "
                    "256 MiB of free scratch space. Never redirect over INPUT.\n");
    return argc < 2 ? 2 : 0;
  }
  Json root(json_object_from_file(argv[1]), json_object_put);
  require(json_object_is_type(root.get(), json_type_object), "invalid input JSON");
  auto* io = json_object_object_get(root.get(), "io");
  fs::path dir;
  if (io) {
    require(json_object_is_type(io, json_type_object), "invalid io");
    dir = str(root.get(), "scratch_mount");
    if (json_object_object_get(root.get(), "scratch_subdir"))
      dir /= str(root.get(), "scratch_subdir");
  } else {
    io = root.get();
    dir = str(io, "storage_path");
    if (!fs::exists(dir)) dir = dir.parent_path();
  }
  require(dir.is_absolute() && fs::canonical(dir) != "/" && fs::is_directory(dir),
          "need an existing scratch directory");
  require(str(io, "backend") == "io_uring", "expected io_uring");
  auto qd = integer(io, "read_qd", 32);
  auto block = integer(io, "block_bytes", 0);
  auto budget = integer(io, "kbudget_mib", 0);
  require(qd > 0 && qd <= 128 && block > 0 && block <= (1 << 30) &&
              block % 4096 == 0 && budget >= 0 && budget <= INT32_MAX,
          "invalid read_qd, block_bytes or kbudget_mib");
  int gpu = 0, rounds = 5;
  double threshold = .95;
  size_t reference = 0;
  for (int i = 2; i < argc; i += 2) {
    require(i + 1 < argc, "missing option value");
    std::string key(argv[i]), arg(argv[i + 1]);
    size_t used = 0;
    if (key == "--gpu") gpu = std::stoi(arg, &used);
    else if (key == "--rounds") {
      rounds = std::stoi(arg, &used);
      require(rounds >= 1 && rounds <= 50, "expected --rounds in [1, 50]");
    } else if (key == "--threshold") threshold = std::stod(arg, &used);
    else if (key == "--control-kib") {
      auto kib = std::stoi(arg, &used);
      require(kib > 0 && kib <= 8192 && kib % 4 == 0, "invalid --control-kib");
      reference = size_t(kib) * 1024;
    } else throw std::invalid_argument("unknown option: " + key);
    require(used == arg.size() && gpu >= 0 && threshold > 0 && threshold <= 1,
            "invalid option value");
  }
  Scratch scratch(dir);
  auto p = probe(scratch, gpu, qd, threshold, reference, rounds);
  auto choice = ckv::paper_chunk(block, p);
  fprintf(stderr, "Eq6=%.1f Eq7=%lu Eq8=%.1f selected=%lu KiB elapsed=%.3fs\n",
          choice.optimum / 1024, choice.minimum / 1024, choice.target / 1024,
          choice.bytes / 1024, elapsed(start));
  require(!budget || uint64_t(budget) * MiB >= choice.bytes,
          "kbudget_mib cannot hold the selected chunk");
  auto* sizing = json_object_new_object();
  json_object_object_add(io, "chunk_sizing", sizing);
  json_object_object_add(sizing, "method", json_object_new_string("paper"));
  json_object_object_add(sizing, "control_us", json_object_new_double(p.control_us));
  json_object_object_add(sizing, "ssd_gib_s", json_object_new_double(p.ssd_gib_s));
  json_object_object_add(sizing, "h2d_gib_s", json_object_new_double(p.h2d_gib_s));
  json_object_object_add(sizing, "dseq_kib", json_object_new_int64(p.dseq_kib));
  json_object_object_add(sizing, "dseq_max_kib", json_object_new_int64(p.dseq_max_kib));
  json_object_object_add(sizing, "ssd_count", json_object_new_int64(p.ssd_count));
  json_object_object_add(sizing, "stripe_kib", json_object_new_int64(p.stripe_kib));
  puts(json_object_to_json_string_ext(root.get(), JSON_C_TO_STRING_PRETTY));
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "ckv-calibrate: %s\n", e.what());
  return 1;
}
