// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cerrno>
#include <cstdint>

namespace ckv {
// A ticket identifies both a reusable host slot and this particular read.
// The metadata owner never recycles it while any GPU still holds a lease.
inline uint32_t window_count(uint32_t capacity, uint64_t bytes) {
  return std::min<uint64_t>({capacity, 128, (1ull << 30) / bytes});
}
// Bound the aggregate write pool across all shards. Stage IDs start at 1.
inline uint32_t stage_count(uint32_t capacity, uint64_t bytes,
                            uint32_t shards) {
  return window_count(capacity, bytes * shards);
}
inline uint64_t flight_id(uint64_t serial, uint32_t slot) {
  return (serial << 8) | slot;
}
inline uint32_t mla_slot(uint64_t id) {
  return id & 0xffffu;
}
inline uint32_t window_index(uint64_t id) {
  return id & 255;
}

// The designated reader or a timed-out peer claims each piece in shared memory.
// Publish only after every stripe has completed. A later lease for the
// same block must not accidentally consume an earlier completion.
struct alignas(64) ReadFence {
  uint64_t state;
  static_assert(__atomic_always_lock_free(sizeof(state), nullptr));
  bool claim(uint64_t id) {
    auto old = __atomic_load_n(&state, __ATOMIC_ACQUIRE);
    while ((old >> 2) < id) {
      if (__atomic_compare_exchange_n(&state, &old, id << 2, false,
                                      __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
        return true;
    }
    return false;
  }
  void finish(uint64_t id, int error) {
    __atomic_store_n(&state, (id << 2) | (error ? 2 : 1), __ATOMIC_RELEASE);
  }
  int result(uint64_t id) const {
    auto word = __atomic_load_n(&state, __ATOMIC_ACQUIRE);
    if ((word >> 2) != id) return -ESTALE;
    if (!(word & 3)) return -EAGAIN;
    return (word & 3) == 1 ? 0 : -EIO;
  }
};
}  // namespace ckv
