// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>
#include <cmath>
#include <stdexcept>

namespace ckv {
// Units in the JSON file: GiB/s, microseconds and KiB per member.
struct ChunkSizingInputs {
  double ssd_gib_s, h2d_gib_s, control_us;
  uint64_t dseq_kib, ssd_count, stripe_kib;
  uint64_t dseq_max_kib = 0;
};
struct ChunkSizingResult {
  double optimum, target;
  uint64_t minimum, bytes;
};

struct SequentialWindow {
  size_t first, last;
  double peak;
};

// Aggregate SSD bandwidth at doubling I/O sizes, starting at one full stripe.
// Keep the contiguous interval around the first peak, without bridging dips.
inline SequentialWindow sequential_window(const std::vector<double>& points,
                                          double threshold) {
  if (points.empty() || !(threshold > 0 && threshold <= 1))
    throw std::invalid_argument("invalid sequential bandwidth scan");
  size_t best = 0;
  for (size_t i = 0; i < points.size(); ++i) {
    if (!(points[i] > 0) || !std::isfinite(points[i]))
      throw std::invalid_argument("invalid bandwidth sample");
    if (points[i] > points[best]) best = i;
  }
  const double cutoff = threshold * points[best];
  size_t first = best, last = best;
  while (first && points[first - 1] >= cutoff) --first;
  while (last + 1 < points.size() && points[last + 1] >= cutoff) ++last;
  return {first, last, points[best]};
}

inline ChunkSizingResult select_chunk_size(uint64_t block,
                                           const ChunkSizingInputs& p) {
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
  const double optimum =
      std::sqrt(double(block) * (p.control_us * 1e-6) * bmax);
  const uint64_t minimum = p.dseq_kib * 1024 * p.ssd_count;
  const double target = std::max(double(minimum), optimum);

  if (p.dseq_max_kib) {
    // Round up to the first measured size at or above the target.
    // If none fits, keep the largest eligible sample in the window.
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
    while (choice < target && choice <= limit / 2) choice *= 2;
    return {optimum, target, minimum, choice};
  }

  // Without a scan, use the same doubling sequence up to one block.
  uint64_t choice = p.stripe_kib * 1024 * p.ssd_count;
  while (choice < target && choice < block) choice *= 2;
  return {optimum, target, minimum, std::min(choice, block)};
}
}  // namespace ckv
