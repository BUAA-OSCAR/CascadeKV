// SPDX-License-Identifier: Apache-2.0
// One rank, one owner of the NVMe ring. No GPU, model or vLLM scheduling.
#include <ckv/metadata.h>
#include <ckv/slots.h>
#include <ckv/io.h>
#include <sched.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <thread>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
using namespace ckv;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
constexpr size_t MiB = 1 << 20;
constexpr int hot = 1024, preload = 2304, rate = 16;
void check(int rc) {
  if (rc) throw std::runtime_error("NVMe error " + std::to_string(rc));
}
struct IO {
  int reader;  // -1 for a write
  Ticket op;
  Clock::time_point submitted;
};

int main(int argc, char** argv) try {
  if (argc != 5)
    throw std::runtime_error("expected io.json, metadata socket, qd, full");
  const int qd = std::stoi(argv[3]),
            capacity = std::stoi(argv[4]) ? 2048 : 4096;
  if (qd < 1 || qd > 64) throw std::runtime_error("bad QD");
  std::vector<int> order(hot);
  for (auto& i : order)
    if (!(std::cin >> i) || i < 0 || i >= hot)
      throw std::runtime_error("bad read set");
  Metadata index(argv[2], argv[1], "fig11", "evict-1m", -1, 1, capacity);
  Metadata worker(argv[2], argv[1], "fig11", "evict-1m", 0, 1, capacity);
  std::vector<Ticket> pinned;
  std::vector<uint64_t> extents;
  ckv_io_t* client;
  check(ckv_open(argv[1], 0, 1, worker.pool().c_str(), &client));
  ckv_layout meta{};
  check(ckv_get_layout(client, &meta));
  cpu_set_t mask;
  CPU_ZERO(&mask);
  CPU_SET(meta.core, &mask);
  if (meta.block_bytes != MiB || meta.capacity_bytes != capacity * MiB)
    throw std::runtime_error("unexpected 1 MiB pool geometry");
  void* base;
  uint64_t ref;
  check(ckv_alloc(client, 256 * MiB, &base, &ref));
  auto marker = [&](int slot) {
    return reinterpret_cast<uint64_t*>(static_cast<char*>(base) + slot * MiB);
  };
  constexpr int last = MiB / sizeof(uint64_t) - 1;
  std::memset(base, 7, 256 * MiB);
  std::unordered_map<uint64_t, IO> pending;
  std::vector<int> counts(qd), pos(qd), free;
  std::iota(pos.begin(), pos.end(), 0);
  for (int i = 0; i < qd; ++i) free.push_back(i);
  int victims[4]{}, writes[4]{}, drained = 0, peak = 0, active = 0, ack = 0;
  Clock::time_point begin = Clock::time_point::max(), end = begin;
  auto write = [&](int i) {
    auto key = std::to_string(i);
    auto op = index.reserve({key}).at(0);
    if (!op.generation)
      throw std::runtime_error("SSD reserve exhausted at write " +
                               std::to_string(i));
    auto now = Clock::now();
    // Preload drains every 64 writes. Timed writes use disjoint offsets.
    int slot = i < preload ? 64 + i % 64 : 128 + i - preload;
    marker(slot)[0] = i + 1;
    marker(slot)[last] = ~(uint64_t(i) + 1);
    uint64_t id;
    check(ckv_write(client, worker.extent(op.slot, op.generation), ref,
                    slot * MiB, 0, MiB, &id));
    pending.emplace(id, IO{-1, op, now});
  };
  auto deadline = Clock::now() + 60s;
  uint64_t last_evictions = 0;
  auto poll = [&]() {
    ckv_result results[CKV_IO_BURST];
    int n = ckv_poll(client, results, CKV_IO_BURST);
    if (n < 0) check(n);
    auto now = Clock::now();
    if (now > deadline) throw std::runtime_error("NVMe drain timed out");
    for (int j = 0; j < n; ++j) {
      auto& r = results[j];
      check(r.status);
      if (r.completed_bytes != MiB) throw std::runtime_error("short I/O");
      IO io = pending.at(r.request_id);
      pending.erase(r.request_id);
      int slot = io.reader;
      if (slot < 0) {
        worker.commit(io.op);
        // Sample only on write completions, never in the read polling loop.
        auto evicted = index.evictions();
        if (now >= begin && now < end)
          victims[(now - begin) / 1s] += evicted - last_evictions;
        last_evictions = evicted;
        ++ack;
        if (now >= begin && now < end) ++writes[(now - begin) / 1s];
      } else {
        ++drained;
        --active;
        if (io.submitted >= begin && now < end) ++counts[slot];
        free.push_back(slot);
      }
    }
  };
  for (int i = 0; i < preload; ++i) {
    write(i);
    if ((i + 1) % 64 == 0) {
      while (!pending.empty()) poll();
      // Stabilize occupancy between preload bursts. Never pause timed writes.
      while (index.evictions() + Slots::target(capacity) < size_t(i + 1)) {
        if (Clock::now() > deadline)
          throw std::runtime_error("preload eviction stalled");
        std::this_thread::sleep_for(100us);
      }
    }
    if (i + 1 == hot) {
      std::vector<std::string> keys;
      for (int j = 0; j < hot; ++j) keys.push_back(std::to_string(j));
      pinned = index.acquire(keys);
      if (pinned.size() != hot)
        throw std::runtime_error("missing foreground keys");
      for (auto t : pinned)
        extents.push_back(worker.extent(t.slot, t.generation));
    }
  }
  // The recycler runs in ckv-meta. Pin only the NVMe poller here.
  check(sched_setaffinity(0, sizeof(mask), &mask));
  last_evictions = index.evictions();
  const auto start = Clock::now();
  begin = start + 1s;
  end = begin + 4s;
  deadline = end + 30s;
  int sent = 0;
  while (Clock::now() < end || !pending.empty() || sent < 5 * rate) {
    while (sent < 5 * rate &&
           Clock::now() >= start + (2 * sent + 1) * 1s / (2 * rate))
      write(preload + sent++);
    while (!free.empty() && Clock::now() < end) {
      int slot = free.back();
      free.pop_back();
      auto b = extents[order[pos[slot]++ % hot]];
      uint64_t id;
      auto now = Clock::now();
      check(ckv_read(client, b, ref, slot * MiB, 0, MiB, &id));
      pending.emplace(id, IO{slot, {}, now});
      peak = std::max(peak, ++active);
    }
    poll();
  }
  if (ack != preload + 5 * rate) throw std::runtime_error("lost write");
  for (int slot = 0; slot < qd; ++slot) {
    if (pos[slot] == slot)
      throw std::runtime_error("foreground reader never submitted I/O");
    uint64_t tag = order[(pos[slot] - 1) % hot] + 1;
    if (marker(slot)[0] != tag || marker(slot)[last] != ~tag)
      throw std::runtime_error("wrong foreground data");
  }
  worker.release(pinned);
  check(ckv_free(client, ref));
  ckv_close(client);
  std::cout << "{\"marker_check\":true,\"reads_drained\":" << drained
            << ",\"peak_outstanding\":" << peak << ",\"slot_counts\":[";
  for (int i = 0; i < qd; ++i) std::cout << (i ? "," : "") << counts[i];
  std::cout << "],\"bins\":[";
  for (int i = 0; i < 4; ++i)
    std::cout << (i ? "," : "") << "{\"seconds\":1,\"victims\":" << victims[i]
              << ",\"write_mib\":" << writes[i] << "}";
  std::cout << "]}\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
