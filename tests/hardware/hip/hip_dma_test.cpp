// SPDX-License-Identifier: Apache-2.0
// Verify actual HIP transfers against CPU indexing, including skipped rows,
// disjoint byte ranges that split a token, and a reverse page map.
#include "hip/backend.h"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
using namespace cascadekv;

#define REQUIRE(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (0)
#define HIP(expr) REQUIRE((expr) == hipSuccess)

void verify(bool mla, bool batch, int streams = 0, int width = 1152,
            const char* profile = nullptr) {
  Geometry g{};
  g.page = 16;
  g.layers = mla ? 27 : 48;
  g.width = mla ? width : 2048;
  g.mla = mla;
  g.blocks = 16;
  g.ranks = 1;
  const size_t layer = kBlock * g.width;
  const size_t bytes = g.layers * layer * (mla ? 1 : 2);
  const size_t page = bytes / g.blocks;
  unsigned char *pool = nullptr, *snapshot = nullptr;
  HIP(hipMalloc(&pool, bytes));
  HIP(hipMalloc(&snapshot, bytes));
  for (int i = 0; i < (mla ? g.layers : 1); ++i)
    g.pools.push_back(uintptr_t(pool + i * layer));
  auto* host = static_cast<unsigned char*>(std::aligned_alloc(4096, bytes));
  REQUIRE(host);
  for (size_t i = 0; i < bytes; ++i) host[i] = (i ^ (i >> 12) ^ (i >> 18)) % 251;
  HIP(hipHostRegister(host, bytes, hipHostRegisterDefault));
  device::Layout layout{};
  layout.init(g);
  REQUIRE(layout.bytes == bytes);
  if (!mla) {
    ckv::KVLayout kv{};
    kv.ranks = 8;
    kv.kv_heads = 4;
    auto replica = g;
    replica.ranks = kv.ranks;
    replica.rank = 7;
    layout.configure(replica, kv);
    REQUIRE(layout.shards == 4 && layout.shard == 3);
  }
  auto* file = std::tmpfile();
  REQUIRE(file);
  if (profile)
    std::fputs(profile, file);
  else
    std::fprintf(file, R"({"mla_batch_dma":%s,"hip_mla_scatter_streams":%d})",
                 batch ? "true" : "false", streams);
  if (mla && !batch && streams == 0) streams = 2;
  REQUIRE(!std::fflush(file));
  g.profile = "/proc/self/fd/" + std::to_string(fileno(file));
  device::Stream stream{};
  REQUIRE(!layout.restore_stream(&stream, g, host));
  std::fclose(file);
  REQUIRE(layout.restore_streams() == (streams ? streams : (mla ? 1 : 2)));
  REQUIRE(layout.batch == batch && layout.scratch == bool(streams));
  device::Stream second{};
  void* scratch[2]{};
  for (int i = 0; i < streams; ++i) HIP(hipMalloc(&scratch[i], bytes));
  if (streams == 2) {
    REQUIRE(!layout.restore_stream(&second, g, nullptr));
    uint64_t ids[] = {uintptr_t(stream), uintptr_t(second)};
    uint64_t alias[] = {uintptr_t(scratch[0]), uintptr_t(scratch[0])};
    REQUIRE(!layout.open(g, ids, alias));
  }
  int64_t slots[kBlock];
  Op op{};
  for (int p = 0; p < g.blocks; ++p) {
    op.pages[p] = g.blocks - 1 - p;
    for (int t = 0; t < g.page; ++t)
      slots[p * g.page + t] = op.pages[p] * g.page + t;
  }
  // The writer tag must survive the shared extent encoding, including
  // a full-width extent ID. MLA references always carry writer zero.
  device::Mapping mapping{};
  for (unsigned tp : {0u, 1u, 2u, 4u, 8u}) {
    auto ref = ckv::KVLayout::pack_extent(tp, UINT32_MAX);
    REQUIRE(mapping.prepare(host, slots, kBlock, 0, ref).writer_tp == tp);
  }
  device::Transfer transfer{};
  transfer.scratch_bytes = bytes;
  transfer.layers = g.layers;
  transfer.width = g.width;
  transfer.page_tokens = g.page;
  transfer.capacity = mla ? kBlock : g.blocks;
  transfer.batched = batch;
  transfer.mla_batch_dma = mla && batch;
  if (mla) std::copy(g.pools.begin(), g.pools.end(), transfer.ptrs);
  else transfer.pool = pool;
  std::vector<unsigned char> expected(bytes), out(bytes);
  for (size_t split : {bytes / 2 + 13, size_t(1 << 20)}) {
    for (int skip : {37, 256, 0}) {
      HIP(hipMemsetAsync(pool, 0xee, bytes, stream));
      std::fill(expected.begin(), expected.end(), 0xee);
      for (int t = skip; t < kBlock; ++t) {
        for (int plane = 0; plane < g.layers * (mla ? 1 : 2); ++plane) {
          auto offset = [&](size_t slot) -> size_t {
            if (mla) return plane * layer + slot * g.width;
            return slot / g.page * page + (plane * g.page + slot % g.page) * g.width;
          };
          std::memcpy(expected.data() + offset(slots[t]), host + offset(t), g.width);
        }
      }
      TransferBlock b[] = {{host, slots, kBlock, skip, 0}, {host, slots, kBlock, skip, 0}};
      TransferRange r[] = {{split, bytes - split}, {0, split}};
      if (streams == 2) {
        HIP(hipStreamSynchronize(stream));  // the initial sentinel must be visible
        REQUIRE(!transfer.submit(b, r, 1, stream, scratch[0]));
        REQUIRE(!transfer.submit(b + 1, r + 1, 1, second, scratch[1]));
        HIP(hipStreamSynchronize(second));
      } else {
        REQUIRE(!transfer.submit(b, r, 2, stream, scratch[0]));
      }
      HIP(hipStreamSynchronize(stream));
      HIP(hipMemcpy(out.data(), pool, bytes, hipMemcpyDeviceToHost));
      REQUIRE(out == expected);
    }
  }
  REQUIRE(!layout.save(g, op, slots, snapshot, stream));
  HIP(hipStreamSynchronize(stream));
  HIP(hipMemcpy(out.data(), snapshot, bytes, hipMemcpyDeviceToHost));
  REQUIRE(!std::memcmp(host, out.data(), bytes));
  TransferBlock bad{host, slots, kBlock, 0, 0};
  TransferRange full{0, bytes};
  if (streams) {
    REQUIRE(transfer.submit(&bad, &full, 1, stream, nullptr) == hipErrorInvalidValue);
    transfer.scratch_bytes = bytes - 1;
    REQUIRE(transfer.submit(&bad, &full, 1, stream, scratch[0]) == hipErrorInvalidValue);
    transfer.scratch_bytes = bytes;
  }
  std::copy_n(slots + 16, 16, slots);
  REQUIRE(transfer.submit(&bad, &full, 1, stream, scratch[0]) == hipErrorInvalidValue);
  if (second) REQUIRE(!device::destroy_stream(second));
  REQUIRE(!device::destroy_stream(stream));
  for (auto p : scratch) if (p) HIP(hipFree(p));
  HIP(hipHostUnregister(host));
  std::free(host);
  HIP(hipFree(snapshot));
  HIP(hipFree(pool));
  std::printf("PASS %s batch=%d scatter_streams=%d bytes=%zu\n", mla ? "MLA" : "GQA", batch, streams, bytes);
}
int main() {
  HIP(hipSetDevice(0));
  // Exercise the board default without either restore override.
  const bool mi210 = device::model_name(0).find("MI210") != std::string::npos;
  verify(true, !mi210, mi210 ? 2 : 0, 1152, "{}");
  verify(true, true);
  verify(true, false, 2, 1152, R"({"mla_batch_dma":false})");
  verify(true, false, 1, 1152, R"({"hip_mla_scatter_streams":1})");
  verify(true, false);
  verify(true, false, 1);
  verify(true, false, 2);
  verify(true, false, 2, 1024);
  verify(false, true);
}
