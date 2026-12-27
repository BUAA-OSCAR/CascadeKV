// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "config.h"
#include <chrono>
#include <cstdio>
#include <ctime>
#include <numeric>
#include <string>
#include <system_error>

namespace ckv::calibration {
constexpr size_t MiB = 1ull << 20, pool = 256 * MiB;
constexpr double GiB = 1ull << 30;
using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}
inline uint64_t cpu_ns() {
  timespec t{};
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t))
    throw std::system_error(errno, std::generic_category(), "clock_gettime");
  return t.tv_sec * 1000000000ull + t.tv_nsec;
}
struct Options {
  int gpu = 0, rounds = 5;
  double threshold = .95;
  size_t reference = 0;
};
inline Options options(int argc, char** argv) {
  Options opt;
  for (int i = 2; i < argc; i += 2) {
    if (i + 1 == argc) throw std::invalid_argument("missing option value");
    std::string key(argv[i]), arg(argv[i + 1]);
    size_t used = 0;
    if (key == "--gpu") opt.gpu = std::stoi(arg, &used);
    else if (key == "--rounds") opt.rounds = std::stoi(arg, &used);
    else if (key == "--threshold") opt.threshold = std::stod(arg, &used);
    else if (key == "--control-kib") {
      auto kib = std::stoi(arg, &used);
      if (kib < 4 || kib > 8192 || kib % 4)
        throw std::invalid_argument("invalid --control-kib");
      opt.reference = size_t(kib) * 1024;
    } else throw std::invalid_argument("unknown option: " + key);
    if (used != arg.size() || opt.gpu < 0 || opt.rounds < 1 || opt.rounds > 50 ||
        !(opt.threshold > 0 && opt.threshold <= 1))
      throw std::invalid_argument("invalid option value: " + key);
  }
  return opt;
}
inline size_t transfer_limit(size_t block, unsigned depth) {
  if (!depth) throw std::invalid_argument("zero calibration queue depth");
  const size_t budget = pool / depth;
  return std::min({8 * MiB, block, budget - budget % 4096});
}
struct Plan {
  size_t stripe, members, reference;
  unsigned qd;
  Options opt;
  std::vector<size_t> sizes;
  Plan(size_t unit, size_t n, size_t block, unsigned depth, Options opts)
      : stripe(unit), members(n), reference(opts.reference), qd(depth), opt(opts) {
    if (!n || !unit || unit % 4096 || !depth || unit > 8 * MiB / n)
      throw std::invalid_argument("invalid calibration geometry");
    const size_t width = unit * n;
    const size_t cap = transfer_limit(block, depth);
    for (auto size = width; size <= cap; size *= 2) sizes.push_back(size);
    if (!reference) reference = width;
    if (sizes.empty() || reference > cap || reference % 4096)
      throw std::invalid_argument("full stripe and control size must fit block and per-read budget");
    std::fprintf(stderr, "ckv-calibrate: members=%zu stripe_KiB=%zu qd=%u threshold=%.3f control_KiB=%zu\n",
                 n, unit / 1024, depth, opt.threshold, reference / 1024);
  }
  size_t staging() const { return std::max(reference, sizes.back()) * qd; }
};
struct Sample {
  double bandwidth, issue_us;
  // One timed submission and one completion per request, unless batched.
  double timer_pairs = 2;
};

// Both backends use an identical size sweep and fixed-size control samples.
// The callback drains all submitted reads before returning.
template <class Scan>
ChunkSizingInputs measure(const Plan& p, std::pair<double, double> h2d, Scan scan) {
  std::vector<double> clock;
  for (int i = 0; i < 501; ++i) {
    auto a = cpu_ns();
    clock.push_back((cpu_ns() - a) / 1e3);
  }
  std::sort(clock.begin(), clock.end());
  const double timer = clock[clock.size() / 2];
  scan(p.sizes.front(), .025);
  double control = 0;
  for (int i = 0; i < 7; ++i) {
    auto r = scan(p.reference, .015);
    control += r.issue_us - r.timer_pairs * timer;
  }
  std::vector<double> samples(p.sizes.size());
  for (int pass = 0; pass < p.opt.rounds; ++pass) {
    std::fprintf(stderr, "ckv-calibrate: SSD round %d/%d (KiB=GiB/s)", pass + 1, p.opt.rounds);
    for (size_t j = 0; j < samples.size(); ++j) {
      const size_t i = pass % 2 ? samples.size() - 1 - j : j;
      const auto r = scan(p.sizes[i], .032);
      if (!(r.bandwidth > 0 && std::isfinite(r.bandwidth)))
        throw std::runtime_error("invalid SSD sample");
      std::fprintf(stderr, " %zu=%.4f", p.sizes[i] / 1024, r.bandwidth);
      samples[i] += r.bandwidth;
    }
    std::fprintf(stderr, "\n");
  }
  for (size_t i = 0; i < samples.size(); ++i) {
    samples[i] /= p.opt.rounds;
    std::fprintf(stderr, "%5zu KiB: %6.2f GiB/s aggregate mean\n",
                 p.sizes[i] / 1024, samples[i]);
  }
  const auto w = sequential_window(samples, p.opt.threshold);
  const size_t lower = p.sizes[w.first] / 1024, upper = p.sizes[w.last] / 1024;
  double io = control / 7;
  double copy = h2d.second - timer / 16;
  if (!(io > 0 && copy > 0)) throw std::runtime_error("unstable CPU clock; retry");
  std::fprintf(stderr, "SSD=%.3f H2D=%.3f GiB/s Dseq=%zu..%zu KiB/SSD Tctrl=%.3f+%.3f us\n",
               w.peak, h2d.first, lower / p.members, upper / p.members, io, copy);
  std::fprintf(stderr, "Qualified I/O range=%zu..%zu KiB (%.1f%% of peak)\n",
               lower, upper, p.opt.threshold * 100);
  return {w.peak, h2d.first, io + copy, lower / p.members, p.members,
          p.stripe / 1024, upper / p.members};
}
inline void fields(json_object* obj, const ChunkSizingInputs& p) {
  json_object_object_add(obj, "control_us", json_object_new_double(p.control_us));
  json_object_object_add(obj, "ssd_gib_s", json_object_new_double(p.ssd_gib_s));
  json_object_object_add(obj, "h2d_gib_s", json_object_new_double(p.h2d_gib_s));
  json_object_object_add(obj, "dseq_kib", json_object_new_int64(p.dseq_kib));
  json_object_object_add(obj, "dseq_max_kib", json_object_new_int64(p.dseq_max_kib));
  json_object_object_add(obj, "ssd_count", json_object_new_int64(p.ssd_count));
  json_object_object_add(obj, "stripe_kib", json_object_new_int64(p.stripe_kib));
}
inline void output(json_object* root, json_object* io, size_t block,
                   const ChunkSizingInputs& p, Clock::time_point start) {
  auto choice = select_chunk_size(block, p);
  std::fprintf(stderr, "Eq6=%.1f Eq7=%lu Eq8=%.1f selected=%lu KiB elapsed=%.3fs\n",
               choice.optimum / 1024, choice.minimum / 1024, choice.target / 1024,
               choice.bytes / 1024, elapsed(start));
  auto* sizing = json_object_new_object();
  fields(sizing, p);
  json_object_object_add(io, "chunk_sizing", sizing);
  if (std::puts(json_object_to_json_string_ext(root, JSON_C_TO_STRING_PRETTY)) < 0 ||
      std::fflush(stdout)) throw std::runtime_error("cannot write calibrated profile");
}
}  // namespace ckv::calibration
