// SPDX-License-Identifier: Apache-2.0
// Exercise the ordinary snapshot codec with sparse slots and binary keys.
#include "ckv/pool.h"
#include "wire.h"
#include <cstdlib>

using namespace ckv;
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  auto p = Profile::load(argv[2]);
  const bool write = std::string(argv[1]) == "write";
  auto dev = open_pool_device(p, write ? PoolMode::Create : PoolMode::Inspect);
  Snapshot s(*dev, p.capacity,
             pack({"ckv-v1", "mla-test"}) + p.storage_identity());
  std::vector<IndexRow> rows{{3, 10, std::string("a\0b", 3), 4},
                             {1, 27, "c", 2}};
  std::unique_ptr<void, decltype(&std::free)> buf(
      std::aligned_alloc(4096, p.disk_bytes()), std::free);
  if (!buf || p.disk_bytes() > PoolDevice::window) return 1;
  if (!write) {
    std::string prefix;
    Snapshot offline(*dev, p.capacity, p.storage_identity());
    auto actual = offline.load(&prefix);
    if (prefix != pack({"ckv-v1", "mla-test"})) return 1;
    if (actual.size() != rows.size()) return 1;
    for (size_t i = 0; i < rows.size(); ++i) {
      if (rows[i].version != actual[i].version || rows[i].key != actual[i].key)
        return 1;
      rows[i].extent = actual[i].extent;
    }
  }
  for (auto& row : rows) {
    auto data = static_cast<unsigned char*>(buf.get());
    if (write) std::memset(data, row.version, p.disk_bytes());
    dev->block(write, row.extent, 0, data, p.disk_bytes());
    for (size_t i = 0; i < p.disk_bytes(); ++i)
      if (data[i] != row.version) return 1;
  }
  if (write) s.save(rows);
}
