// SPDX-License-Identifier: Apache-2.0
// One NPU emulates each reader. No model, disk, or TP process group needed.
#include "ascend/copy.h"
#include "ckv/shard.h"
#include <acl/acl.h>
#include <cstdio>
#include <stdexcept>

using namespace cascadekv;
static void check(int rc) {
  if (rc) throw std::runtime_error("Ascend error " + std::to_string(rc));
}
static void test(aclrtStream stream, unsigned writer, unsigned reader,
                 unsigned rank, int pitch, int page, int skip) {
  constexpr int tokens = ckv::KVLayout::tokens, planes = 6;
  constexpr int rows = tokens * planes;
  const int src = pitch / writer, dst = pitch / reader;
  const size_t bytes = rows * dst;
  unsigned char* host;
  void* dev;
  check(aclrtMallocHost(reinterpret_cast<void**>(&host), rows * pitch));
  check(aclrtMalloc(&dev, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
  check(aclrtMemset(dev, bytes, 0, bytes));
  auto byte = [](int row, int x) {
    return 1 + ((row * 37 ^ x * 29 ^ (x >> 5)) % 255);
  };
  for (int i = 0; i < rows * pitch; ++i)
    host[i] = byte(i / src % rows, i / (rows * src) * src + i % src);
  ascend::Layout layout{{}, tokens, {dst, dst}, reader, rank};
  for (int i = 0; i < planes; ++i)
    layout.pools.push_back(uintptr_t(dev) + i * tokens * dst);
  int64_t slots[tokens];
  for (int i = 0; i < tokens; ++i)
    slots[i] = ((i / page * 7 + 3) % (tokens / page)) * page + i % page;
  auto range = ckv::page_range(bytes, reader, rank, writer, 0, bytes);
  ascend::Mapping map;
  auto block = map.prepare(host + range.source, slots, tokens, skip,
                           ckv::KVLayout::pack_extent(writer, 1));
  for (size_t pos = 0; pos < bytes;) {
    const auto n = std::min<size_t>(bytes - pos, 19 * 4096);
    check(
        ascend::copy(layout, block, pos, n, ACL_MEMCPY_HOST_TO_DEVICE, stream));
    pos += n;
  }
  check(aclrtSynchronizeStream(stream));
  check(aclrtMemcpy(host, bytes, dev, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
  for (int row = 0; row < rows; ++row) {
    const int token = row % tokens;
    const int slot = row - token + slots[token];
    for (int x = 0; x < dst; ++x)
      if (host[slot * dst + x] !=
          (token < skip ? 0 : byte(row, rank * dst + x)))
        throw std::runtime_error("incorrect KV head or prefix overwrite");
  }
  check(aclrtFree(dev));
  check(aclrtFreeHost(host));
}

int main() {
  check(aclInit(nullptr));
  check(aclrtSetDevice(0));
  aclrtStream stream;
  check(aclrtCreateStream(&stream));
  for (unsigned writer : {1, 2, 4, 8})
    for (unsigned reader : {1, 2, 4, 8})
      for (unsigned rank = 0; rank < reader; ++rank) {
        test(stream, writer, reader, rank, 1536, 16, 19);
        test(stream, writer, reader, rank, 2048, 128, 0);
      }
  check(aclrtDestroyStream(stream));
  check(aclrtResetDevice(0));
  check(aclFinalize());
  std::puts("PASS Ascend cross-TP KVCache copies");
}
