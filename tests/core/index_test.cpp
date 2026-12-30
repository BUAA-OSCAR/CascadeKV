// SPDX-License-Identifier: Apache-2.0
#include "test_pool.h"
#include "wire.h"
#include "ckv/slots.h"

#include <unistd.h>

#include <iostream>
#include <thread>
#include <chrono>
#include <numeric>
#include <stdexcept>

#define CHECK(condition)                                    \
  do {                                                      \
    if (!(condition)) throw std::runtime_error(#condition); \
  } while (false)

// Cross a real SOCK_SEQPACKET boundary on both write and restore. The last
// block is outside the first packet, and a local hit can shift that boundary.
static void long_prefix() {
  using namespace cascadekv;
  constexpr int limit = ckv::max_keys;
  constexpr int blocks = limit + 1;
  constexpr int tokens = blocks * kBlock;
  TestPool pool(2 * blocks, 1);
  Index index("long", pool.capacity, 1, 16, true, pool.cfg, pool.socket, "test");
  auto worker = pool.client("long", 0);
  std::vector<std::string> keys;
  for (int i = 0; i < blocks; ++i) keys.push_back(std::to_string(i));
  std::vector<uint32_t> pages(tokens / 16);
  std::iota(pages.begin(), pages.end(), 0);

  CHECK(!index.lookup("cold", keys, tokens, 0));
  index.allocate("cold", pages, 0);
  index.advance("cold", {}, 0, tokens);
  auto saved = index.finish_step().writes;
  CHECK(saved.size() == blocks);
  for (int i = 0; i < blocks; ++i) {
    CHECK(saved[i].pages[0] == uint32_t(i * kBlock / 16));
    worker.commit(TestPool::ticket(saved[i]));
  }
  index.drop("cold");
  CHECK(index.lookup("exact", keys, limit * kBlock, 0) == limit * kBlock - 1);
  index.drop("exact");
  CHECK(index.lookup("local", keys, tokens, kBlock) == tokens - kBlock - 1);
  index.drop("local");
  CHECK(index.lookup("hit", keys, tokens, 0) == tokens - 1);
  index.allocate("hit", pages, tokens - 1);
  auto plan = index.finish_step();
  CHECK(plan.groups.size() == 1 && plan.groups[0].second == blocks);
  CHECK(plan.reads.size() == blocks);
  std::vector<ckv::Ticket> tickets;
  for (int i = 0; i < blocks; ++i) {
    CHECK(plan.reads[i].version == saved[i].version);
    tickets.push_back(TestPool::ticket(plan.reads[i]));
  }
  worker.release(tickets);
  index.drop("hit");
  CHECK(worker.probe(keys) == keys.size());

  // A later hit must never bridge a miss in the first packet.
  keys[limit - 1] = "missing";
  CHECK(worker.probe(keys) == limit - 1);
  CHECK(index.lookup("gap", keys, tokens, 0) == (limit - 1) * kBlock);
  index.drop("gap");
  keys[limit - 1] = std::to_string(limit - 1);
  keys.back() = "missing";
  CHECK(index.lookup("tail", keys, tokens, 0) == limit * kBlock);
  index.drop("tail");
}

// All lookups pin one physical slot. A single leaked lease prevents reuse.
static void batch_cleanup() {
  TestPool pool(1, 1);
  auto scheduler = pool.client("cleanup", -1);
  auto worker = pool.client("cleanup", 0);
  std::vector<std::string> keys(2 * ckv::max_keys + 1, "key");
  keys.back().clear();
  try {
    scheduler.reserve(keys);
    CHECK(false);
  } catch (const std::invalid_argument&) {
  }
  auto write = scheduler.reserve({"key"}).at(0);
  CHECK(write.generation);
  worker.commit(write);
  try {
    scheduler.acquire(keys);
    CHECK(false);
  } catch (const std::invalid_argument&) {
  }
  keys.back() = "key";
  auto pins = scheduler.acquire(keys);
  CHECK(pins.size() == keys.size());
  scheduler.cancel(pins);
  worker.release(scheduler.acquire(keys));
  CHECK(scheduler.reserve({"replacement"}).at(0).generation);
}

// Page-oriented readers only lease after device allocation. A failed
// allocation on rank one cannot leave an outstanding pin on rank zero.
static void worker_leases() {
  TestPool pool(1, 2);
  auto a = pool.client("pages", 0);
  auto b = pool.client("pages", 1);
  auto t = a.reserve({"a"}).at(0);
  a.commit(t);
  CHECK(b.probe({"a"}) == 0);
  b.commit(t);
  CHECK(b.probe({"a", "missing"}) == 1);
  auto a_read = a.acquire({"a"});
  CHECK(a_read.size() == 1 && !a.reserve({"b"})[0].generation);
  a.release(a_read);
  auto next = a.reserve({"b"}).at(0);
  CHECK(next.generation && b.acquire({"a"}).empty());
  a.commit(next);
  b.commit(next);
  auto left = a.acquire({"b"}), right = b.acquire({"b"});
  CHECK(left.size() == 1 && right.size() == 1);
  a.release(left);
  CHECK(!a.reserve({"c"})[0].generation);
  b.release(right);
  CHECK(a.reserve({"c"})[0].generation);
}

int main(int argc, char** argv) {
  CHECK(argc == 2);
  TestPool::executable = argv[1];
  long_prefix();
  batch_cleanup();
  worker_leases();
  using namespace cascadekv;
  std::string path = "test-index-" + std::to_string(getpid());
  TestPool t(2, 2);
  Index idx(path, 2, 2, 16, false, t.cfg, t.socket, "test");
  auto w0 = t.client(path, 0), w1 = t.client(path, 1);
  std::vector<uint32_t> pages(33);
  std::iota(pages.begin(), pages.end(), 4);
  CHECK(idx.lookup("cold", {"A", "B"}, 516, 0) == 0);
  idx.allocate("cold", {pages.begin(), pages.begin() + 12}, 0);
  idx.advance("cold", {}, 0, 192);
  CHECK(idx.finish_step().writes.empty());
  idx.advance("cold", {pages.begin() + 12, pages.end()}, 192, 324);
  auto first = idx.finish_step();
  CHECK(first.writes.size() == 2 && first.reads.empty());
  CHECK(first.writes.at(1).pages[15] == 35);
  idx.drop("cold");
  auto a = first.writes[0], b = first.writes[1];
  w0.commit(TestPool::ticket(a));
  w1.commit(TestPool::ticket(b));
  w0.commit(TestPool::ticket(b));
  CHECK(idx.lookup("r", {"A", "B"}, 516, 0) == 0);
  w1.commit(TestPool::ticket(a));
  CHECK(idx.lookup("r", {"A", "B"}, 512, 0) == 511);
  CHECK(idx.lookup("r", {"A", "B"}, 511, 32) == 224);
  idx.allocate("r", pages, 224);
  idx.advance("r", {}, 256, 255);
  CHECK(idx.lookup("new", {"C"}, 270, 0) == 0);
  idx.allocate("new", pages, 0);
  idx.advance("new", {}, 0, 270);
  auto next = idx.finish_step();
  CHECK(next.reads.size() == 1 && next.reads[0].skip == 32);
  CHECK(next.writes.size() == 1 && next.writes[0].slot == b.slot);
  CHECK(idx.evictions() == 1);
  CHECK(idx.lookup("r", {"A", "B"}, 516, 0) == 256);
  idx.allocate("r", pages, 256);
  CHECK(idx.lookup("d", {"D"}, 270, 0) == 0);
  idx.allocate("d", pages, 0);
  idx.advance("d", {}, 0, 270);
  CHECK(idx.finish_step().writes.empty());  // A pinned, C not yet committed
  w0.commit(TestPool::ticket(next.writes[0]));
  bool stale = false;
  try {
    w1.commit(TestPool::ticket(b));
  } catch (const std::runtime_error&) {
    stale = true;
  }
  CHECK(stale);
  CHECK(idx.lookup("r", {"C"}, 270, 0) == 0);
  w1.commit(TestPool::ticket(next.writes[0]));
  CHECK(idx.lookup("r", {"C"}, 270, 0) == 256);
  // Two async loads share a slot. Cancellation must not release either pin
  // before the corresponding TP receive acknowledgement.
  TestPool at(1, 2);
  Index ai(path, 1, 2, 16, true, at.cfg, at.socket, "test");
  auto a0 = at.client(path, 0), a1 = at.client(path, 1);
  auto save = [&](const std::string& key) {
    CHECK(!ai.lookup("writer", {key}, 257, 0));
    ai.allocate("writer", pages, 0);
    ai.advance("writer", {}, 0, 257);
    return ai.finish_step();
  };
  auto op = save("A").writes.at(0);
  a0.publish(op.stage, op.version);
  CHECK(!ai.lookup("early", {"A"}, 257, 0));
  a1.publish(op.stage, op.version);
  CHECK(ai.lookup("early", {"A"}, 257, 0) == 256);
  ai.drop("early");  // cancel the successful lookup before allocation
  CHECK(save("B").writes.empty());  // staged writes cannot be evicted
  a0.commit(TestPool::ticket(op));
  a1.commit(TestPool::ticket(op));
  for (auto id : {"cancel", "keep"}) {
    CHECK(ai.lookup(id, {"A"}, 257, 0) == 256);
    ai.allocate(id, pages, 256);
  }
  auto batch = ai.finish_step();
  CHECK(batch.groups.size() == 2 && batch.reads.size() == 2);
  ai.drop("cancel");
  CHECK(save("B").writes.empty());
  a0.release({TestPool::ticket(batch.reads[0])});
  a1.release({TestPool::ticket(batch.reads[0])});
  CHECK(save("B").writes.empty());
  a0.release({TestPool::ticket(batch.reads[1])});
  CHECK(save("B").writes.empty());
  a1.release({TestPool::ticket(batch.reads[1])});
  ai.allocate("keep", pages, 0);
  CHECK(ai.finish_step().reads.empty());
  CHECK(save("B").writes.size() == 1);
  // Hit protection starts at lookup, before the scheduler has GPU pages.
  // With seven resident entries and one spare, a writer can commit without
  // waiting for the pinned front of the LRU to be released.
  TestPool pt(8, 1);
  Index pool(path, 8, 1, 16, false, pt.cfg, pt.socket, "test");
  auto writer = pt.client(path, 0);
  auto insert = [&](int i) {
    CHECK(!pool.lookup("w", {std::to_string(i)}, 257, 0));
    pool.allocate("w", pages, 0);
    pool.advance("w", {}, 0, 257);
    auto op = pool.finish_step().writes.at(0);
    writer.commit(TestPool::ticket(op));
    pool.drop("w");
    return op;
  };
  auto first_op = insert(0);
  for (int i = 1; i < 7; ++i) insert(i);
  CHECK(pool.lookup("pending", {"0"}, 257, 0) == 256);
  CHECK(insert(7).slot == 7);
  for (int i = 0; i < 500 && !pool.evictions(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  CHECK(ckv::Slots::target(8) == 7 && pool.evictions() == 1);
  CHECK(writer.extent(first_op.slot, first_op.version));
  CHECK(!pool.lookup("old", {"1"}, 257, 0));
  pool.allocate("pending", pages, 256);
  CHECK(pool.finish_step().reads.at(0).slot == first_op.slot);
  CHECK(insert(8).slot == 1);
  std::cout << "index tests passed\n";
}
