// SPDX-License-Identifier: Apache-2.0
#include "test_pool.h"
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

int main(int argc, char** argv) {
  CHECK(argc == 2);
  TestPool::executable = argv[1];
  using namespace cascadekv;
  std::string path = "test-index-" + std::to_string(getpid());
  TestPool t(2, 2);
  Index idx(path, 2, 2, 16, false, false, t.cfg, t.socket, "test");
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
  Index ai(path, 1, 2, 16, true, false, at.cfg, at.socket, "test");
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
  Index pool(path, 8, 1, 16, false, false, pt.cfg, pt.socket, "test");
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
