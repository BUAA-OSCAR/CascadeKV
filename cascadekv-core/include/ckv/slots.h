// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <chrono>
#include <stdexcept>
#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <vector>

namespace ckv {
// A live index slot pins its storage mapping. The caller holds mutex while changing the key
// map or pin counts. Only the recycler may retire a live generation.
class Slots {
 public:
  // The dispatcher and checkpoint capture can share the index. Only
  // exclusive owners change the key set, evict entries or remap extents.
  std::shared_mutex mutex;
  std::atomic<uint64_t> evictions{0};
  static uint32_t target(uint32_t capacity) {
    return capacity - std::min(capacity / 8, std::max(64u, capacity / 50));
  }
  explicit Slots(uint32_t capacity)
      : nominal(target(capacity)), positions(capacity) {
    for (auto i = capacity; i; --i) free.push_back(i - 1);
  }
  ~Slots() { stop(); }
  void stop() {
    if (worker.joinable()) {
      {
        std::lock_guard lock(mutex);
        stopping = true;
      }
      wake.notify_one();
      worker.join();
    }
  }
  void setup(std::function<bool(uint32_t)> remove,
             std::function<bool(uint32_t)> postpone) {
    detach = std::move(remove);
    defer = std::move(postpone);
  }
  // Called under mutex, including for slots released by a durable snapshot.
  void release(uint32_t id) { free.push_back(id); }
  void recover(const std::vector<uint32_t>& live) {
    std::vector<bool> used(positions.size());
    for (auto id : live) {
      if (id >= used.size() || used[id])
        throw std::runtime_error("invalid restored slot");
      used[id] = true;
      track(id);
    }
    free.erase(std::remove_if(free.begin(), free.end(),
                              [&](auto id) { return used[id]; }),
               free.end());
    schedule();
  }
  void touch(uint32_t id) { lru.splice(lru.end(), lru, positions[id]); }
  int take() {
    // Tiny pools (<8 slots) have no spare space for a background queue.
    if (free.empty() && nominal == positions.size()) {
      auto it = std::find_if(lru.begin(), lru.end(), detach);
      if (it != lru.end()) {
        auto id = *it;
        lru.erase(it);
        recycle(id);
      }
    }
    if (free.empty()) return -1;  // never wait on a busy reader or a slow disk
    auto id = free.back();
    free.pop_back();
    track(id);
    schedule();
    return int(id);
  }

 private:
  const size_t nominal;
  std::list<uint32_t> lru;
  std::vector<std::list<uint32_t>::iterator> positions;
  std::vector<uint32_t> free;
  std::function<bool(uint32_t)> detach;
  std::function<bool(uint32_t)> defer;
  std::condition_variable_any wake;
  std::thread worker;
  bool stopping = false;
  void track(uint32_t id) {
    lru.push_back(id);
    positions[id] = std::prev(lru.end());
  }
  void schedule() {
    if (lru.size() <= nominal) return;
    if (!worker.joinable()) worker = std::thread([this] { run(); });
    wake.notify_one();
  }
  void recycle(uint32_t id) {
    // Count removal from the live index even if the last snapshot still
    // protects this slot from reuse.
    ++evictions;
    if (!defer(id)) release(id);
  }
  void run() {
    std::unique_lock lock(mutex);
    while (!stopping) {
      wake.wait(lock, [&] { return stopping || lru.size() > nominal; });
      if (stopping) return;
      auto it = lru.begin();
      // Keep the scanner's lock hold bounded even for long pinned prefixes.
      size_t left = lru.size();
      while (!stopping && left && it != lru.end() && lru.size() > nominal) {
        int batch = 64;
        while (left && batch-- && it != lru.end() && lru.size() > nominal) {
          --left;
          auto cur = it++;
          auto id = *cur;
          if (!detach(id)) continue;
          lru.erase(cur);
          recycle(id);
        }
        lock.unlock();
        std::this_thread::yield();
        lock.lock();
      }
      // A reader can still pin every remaining entry.
      if (lru.size() > nominal && !stopping)
        wake.wait_for(lock, std::chrono::milliseconds(2));
    }
  }
};
}  // namespace ckv
