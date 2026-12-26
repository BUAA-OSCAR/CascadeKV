// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/profile.h"
#include <cmath>
#include <stdexcept>

namespace ckv {
// Units in the JSON file: GiB/s, microseconds and KiB per member.
// No defaults: paper mode must use a measured profile.
struct PaperInputs {
  double ssd_gib_s, h2d_gib_s, control_us;
  uint64_t dseq_kib, ssd_count, stripe_kib;
  uint64_t dseq_max_kib = 0;  // Absent in older calibration records.
};
struct PaperChoice {
  double optimum, target;
  uint64_t minimum, bytes;
};

struct BandwidthPoint {
  double bandwidth;
  std::vector<double> per_disk;
};

struct SequentialWindow {
  size_t first, last;
  double peak;
};

// Samples are ordered by increasing I/O size, doubling from one full
// stripe. A disconnected passing point cannot bridge a measured dip.
inline SequentialWindow sequential_window(
    const std::vector<BandwidthPoint>& points, double threshold) {
  if (points.empty() || points.front().per_disk.empty() ||
      !(threshold > 0 && threshold <= 1))
    throw std::invalid_argument("invalid sequential bandwidth scan");
  std::vector<double> peaks(points.front().per_disk.size());
  double peak = 0;
  for (const auto& p : points) {
    if (p.per_disk.size() != peaks.size() || !(p.bandwidth > 0))
      throw std::invalid_argument("invalid bandwidth sample");
    peak = std::max(peak, p.bandwidth);
    for (size_t k = 0; k < peaks.size(); ++k) {
      if (!(p.per_disk[k] > 0))
        throw std::invalid_argument("invalid member bandwidth");
      peaks[k] = std::max(peaks[k], p.per_disk[k]);
    }
  }
  const auto qualifies = [&](size_t i) {
    if (points[i].bandwidth < threshold * peak) return false;
    for (size_t k = 0; k < peaks.size(); ++k)
      if (points[i].per_disk[k] < threshold * peaks[k]) return false;
    return true;
  };
  // Prefer the smaller transfer for equal qualifying peaks.
  size_t best = points.size();
  for (size_t i = 0; i < points.size(); ++i)
    if (qualifies(i) &&
        (best == points.size() || points[i].bandwidth > points[best].bandwidth))
      best = i;
  if (best == points.size())
    throw std::runtime_error("no common saturation point; retry on idle disks");
  size_t first = best, last = best;
  while (first && qualifies(first - 1)) --first;
  while (last + 1 < points.size() && qualifies(last + 1)) ++last;
  return {first, last, peak};
}

inline PaperChoice paper_chunk(uint64_t block, const PaperInputs& p) {
  auto valid = [](double v) { return v > 0 && v <= 1e6; };
  if (!block || block % 4096 || block > (1ull << 30))
    throw std::invalid_argument("invalid block_bytes");
  if (!valid(p.ssd_gib_s)) throw std::invalid_argument("invalid ssd_gib_s");
  if (!valid(p.h2d_gib_s)) throw std::invalid_argument("invalid h2d_gib_s");
  if (!valid(p.control_us)) throw std::invalid_argument("invalid control_us");
  if (!p.ssd_count || p.ssd_count > 65536)
    throw std::invalid_argument("invalid ssd_count");
  if (!p.dseq_kib || p.dseq_kib > (1u << 20))
    throw std::invalid_argument("invalid dseq_kib");
  if (!p.stripe_kib || p.stripe_kib > (1u << 20) || p.stripe_kib % 4)
    throw std::invalid_argument("invalid stripe_kib");

  // Sec. 5.2, Eqs. 6-8. Bandwidth is effective for the whole path.
  const double bmax = std::max(p.ssd_gib_s, p.h2d_gib_s) * (1ull << 30);
  const double square = double(block) * (p.control_us * 1e-6) * bmax;
  const double optimum = std::sqrt(square);
  const uint64_t minimum = p.dseq_kib * 1024 * p.ssd_count;
  const double target = std::max(double(minimum), optimum);

  if (p.dseq_max_kib) {
    // New profiles encode a contiguous set of tested stripe multiples.
    // Compare adjacent Eq. 5 costs directly, so rounding stays in range.
    auto tested = [&](uint64_t kib) {
      auto stripes = kib / p.stripe_kib;
      return kib % p.stripe_kib == 0 && stripes && !(stripes & (stripes - 1));
    };
    if (p.dseq_max_kib < p.dseq_kib || p.dseq_max_kib > (1u << 20) ||
        !tested(p.dseq_kib) || !tested(p.dseq_max_kib))
      throw std::invalid_argument("invalid dseq_kib/dseq_max_kib scan range");
    const uint64_t maximum = p.dseq_max_kib * 1024 * p.ssd_count;
    const uint64_t limit = std::min(block, maximum);
    uint64_t choice = std::min(minimum, block);
    while (choice <= limit / 2 && square > double(choice) * (2 * choice))
      choice *= 2;
    return {optimum, target, minimum, choice};
  }

  // Keep the exact original choice for pools without a measured ceiling.
  // Discretize using full stripes. Piece count does not constrain sizing.
  // For a power-of-two stripe width compare adjacent powers of two as
  // in Sec. 6.3.2. Otherwise consider adjacent full-stripe multiples.
  const uint64_t width = p.stripe_kib * 1024 * p.ssd_count;
  const bool powers = (width & (width - 1)) == 0;
  uint64_t lo = width;
  if (powers) {
    while (lo <= target / 2 && lo < block) lo *= 2;
    while (lo < minimum && lo < block) lo *= 2;
  } else {
    lo = std::max(uint64_t(std::min(target, double(block))) / width,
                  (minimum + width - 1) / width) * width;
  }
  // A block smaller than the required unit is one exact, unpadded I/O.
  if (lo >= block || target >= block)
    return {optimum, target, minimum, block};
  const uint64_t hi = powers ? lo * 2 : lo + width;
  // Eq. 5 after multiplying by Bmax and dropping the constant term.
  // C + square/C is smaller at hi iff square > lo*hi.
  const auto choice = hi <= block && square > double(lo) * hi ? hi : lo;
  return {optimum, target, minimum, choice};
}
}  // namespace ckv
