// SPDX-License-Identifier: Apache-2.0
// Deterministic binary keys and rank-major rows. The same key has equivalent
// content for every writer TP, with distinct bytes on each side of a boundary.
#include "ckv/pool.h"
#include "wire.h"
#include <cstdlib>
#include <cstring>
#include <stdexcept>
using namespace ckv;
int main(int argc, char** argv) {
  if (argc != 5 && argc != 3) return 2;
  auto p = Profile::load(argv[1]);
  if (argc == 3) {
    auto dev = open_pool_device(p, PoolMode::Import);
    dev->page_tags = p.pages();
    Snapshot snap(*dev, p.capacity,
                  pack({"ckv-v1", argv[2]}) + p.storage_identity());
    return snap.load().empty() ? 1 : 0;
  }
  auto first = std::stoul(argv[2]), count = std::stoul(argv[3]);
  auto dev = open_pool_device(p, PoolMode::Create);
  dev->page_tags = p.pages();
  Snapshot s(*dev, p.capacity,
             pack({"ckv-v1", argv[4]}) + p.storage_identity());
  auto bytes = p.disk_bytes();
  auto tp = p.pages() ? p.ranks : 1u;
  auto width = p.row_bytes();
  auto rows = bytes / (width * tp);
  std::unique_ptr<void, decltype(&std::free)> buf(
      std::aligned_alloc(4096, bytes), std::free);
  if (!buf || count > p.capacity) return 1;
  std::vector<IndexRow> index;
  for (size_t i = 0; i < count; ++i) {
    auto key = first + i;
    auto dst = static_cast<unsigned char*>(buf.get());
    for (size_t rank = 0; rank < tp; ++rank)
      for (size_t row = 0; row < rows; ++row)
        for (size_t col = 0; col < width; ++col)
          *dst++ = (key * 23 + row * 17 + rank * width + col +
                    (rank * width + col) / 256) %
                   251;
    for (size_t j = 0; j < bytes; j += PoolDevice::window)
      dev->block(true, i + 1, j, static_cast<char*>(buf.get()) + j,
                 std::min(bytes - j, PoolDevice::window));
    index.push_back({uint32_t(p.capacity - i - 1), i + 1,
                     "key-" + std::to_string(key), p.tagged(i + 1)});
  }
  s.save(index);
  s.save(index);
}
