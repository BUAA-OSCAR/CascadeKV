// SPDX-License-Identifier: Apache-2.0
// Single GPU, no SSD. Replay the SPDK shard ranges into permuted vLLM pages.
#include "backend.h"
#include "ckv/profile.h"
#include "ckv/shard.h"
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace cascadekv::device;
static void check(bool ok) {
  if (!ok) throw std::runtime_error("portable GPU comparison failed");
}
static void gpu(int rc) {
  if (rc) throw std::runtime_error(error_string(rc));
}
int main() try {
  constexpr size_t size = 48ull << 20, rows = 256 * 96;
  unsigned char *src, *dst;
  gpu(allocate_host(reinterpret_cast<void**>(&src), size));
  gpu(allocate(reinterpret_cast<void**>(&dst), size));
  int64_t slots[256];
  for (int i = 0; i < 256; ++i) slots[i] = ((i / 16 * 7 + 3) % 16) * 16 + i % 16;
  Stream stream;
  int priority;
  gpu(create_high_priority_stream(&stream, &priority));
  std::vector<unsigned char> got(size), zero(size);
  // A head-dependent byte pattern detects duplicated shards and bad pitches.
  auto value = [](size_t row, size_t x) {
    return uint8_t(row * 13 + x / 128 * 17 + x % 128);
  };
  for (unsigned writer : {1, 2, 4, 8}) {
    const auto pitch = 2048 / writer;
    for (size_t i = 0; i < size; ++i)
      src[i] = value(i / pitch % rows, i / (rows * pitch) * pitch + i % pitch);
    for (unsigned tp : {1, 2, 4, 8}) {
      Transfer transfer{};
      transfer.pool = dst;
      transfer.page_tp = tp;
      transfer.batched = true;
      transfer.page_tokens = 16;
      transfer.layers = 48;
      transfer.width = 2048 / tp;
      transfer.capacity = 16;
      const size_t bytes = size / tp;
      for (unsigned rank = 0; rank < tp; ++rank) {
        transfer.rank = rank;
        gpu(to_device(dst, zero.data(), bytes, stream));
        for (size_t pos = 0; pos < bytes;) {
          auto n = std::min<size_t>(1280 << 10, bytes - pos);
          auto io = ckv::page_range(bytes, tp, rank, writer, pos, n);
          check(io.offset + io.length <= size);
          TransferBlock block{src + io.source, slots, 256, 0, 0, writer};
          TransferRange range{pos, n};
          gpu(transfer.submit(&block, &range, 1, stream, nullptr));
          pos += n;
        }
        gpu(to_host(got.data(), dst, bytes, stream));
        gpu(drain(stream));
        for (size_t row = 0; row < rows; ++row) {
          auto output = slots[row / 1536 * 16] * 96 + row % 1536;
          for (int x = 0; x < transfer.width; ++x)
            if (got[output * transfer.width + x] != value(row, rank * transfer.width + x)) {
              std::fprintf(stderr, "writer=%u reader=%u rank=%u row=%zu x=%d actual=%u wanted=%u\n",
                           writer, tp, rank, row, x, got[output * transfer.width + x],
                           value(row, rank * transfer.width + x));
              return 1;
            }
        }
      }
      std::printf("Qwen TP%u -> TP%u OK\n", writer, tp);
    }
  }
  const size_t bytes = 7962624;
  for (size_t i = 0; i < bytes; ++i) src[i] = uint8_t(i * 17 + i / 1152);
  Layout layout{};
  gpu(layout.probe_mla_dma(src, stream));
  for (bool batch : {false, true}) {
    if (batch && layout.scratch) continue;
    Transfer transfer{};
    transfer.mla_batch_dma = batch;
    transfer.layers = 27;
    transfer.width = 1152;
    transfer.capacity = 256;
    transfer.scratch_bytes = batch ? 0 : bytes;
    for (int l = 0; l < 27; ++l)
      transfer.ptrs[l] = uintptr_t(dst + l * 256 * 1152);
    gpu(to_device(dst, zero.data(), bytes, stream));
    for (size_t pos = 0; pos < bytes;) {
      size_t n = std::min<size_t>(1 << 20, bytes - pos);
      TransferBlock block{src, slots, 256, 0, 0};
      TransferRange range{pos, n};
      gpu(transfer.submit(&block, &range, 1, stream,
                          batch ? nullptr : dst + bytes));
      pos += n;
    }
    gpu(to_host(got.data(), dst, bytes, stream));
    gpu(drain(stream));
    for (int l = 0; l < 27; ++l)
      for (int t = 0; t < 256; ++t)
        check(!std::memcmp(src + (l * 256 + t) * 1152,
                           got.data() + (l * 256 + slots[t]) * 1152, 1152));
    std::printf("MLA %s priority=%d OK\n", batch ? "batch_dma" : "scatter", priority);
  }
  gpu(destroy_stream(stream));
  gpu(release(dst));
  gpu(release_host(src));
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
