// SPDX-License-Identifier: Apache-2.0
#include "cuda/head_layout.h"
#include <cuda_runtime.h>
#include <cstring>

namespace {
// Qwen2.5-14B BF16: [global head][48 layers][K/V][256 tokens][128 BF16].
// The file backend adds the rank offset. Each kernel handles only the
// supplied chunk, including when it crosses a layer or head boundary.
constexpr int planes = 96, tokens = 256, head_words = 16;
struct SlotMap {
  int64_t slot[tokens];
};
template <bool restore>
__global__ void transpose_heads(uint4* pool, uint4* packed, SlotMap map,
                                int page, int words, int skip, int first,
                                int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int word = first + i;
  int row = word / head_words;
  int t = row % tokens;
  if (t < skip) return;
  int plane = row / tokens % planes;
  int head = row / (tokens * planes);
  auto slot = map.slot[t];
  auto gpu = ((slot / page * planes + plane) * page + slot % page) * words +
             head * head_words + word % head_words;
  if (restore)
    pool[gpu] = packed[i];
  else
    packed[i] = pool[gpu];
}
}  // namespace

int gather_heads(uint64_t pool, const int64_t* slots, int page, int width,
                 void* output, cudaStream_t stream) {
  SlotMap map;
  std::memcpy(map.slot, slots, sizeof(map.slot));
  int n = planes * tokens * (width / 16);
  transpose_heads<false><<<(n + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<uint4*>(pool), static_cast<uint4*>(output), map,
      page, width / 16, 0, 0, n);
  return cudaGetLastError();
}

int restore_heads(void* pool, TransferBlock* blocks, const TransferRange* ranges,
                  int count, int page, int width, int capacity, int device,
                  cudaStream_t stream, void* scratch) {
  auto rc = cudaSetDevice(device);
  if (rc != cudaSuccess) return rc;
  const uint64_t total = planes * tokens * width;
  for (int i = 0; i < count; ++i) {
    auto& b = blocks[i];
    auto [off, len] = ranges[i];
    if (!scratch || !b.host || !b.slots || b.tokens != tokens || b.skip < 0 ||
        b.skip > tokens || !len || (off | len) % 16 || off >= total ||
        len > total - off)
      return cudaErrorInvalidValue;
    SlotMap map;
    std::memcpy(map.slot, b.slots, sizeof(map.slot));
    for (int t = 0; t < tokens; t += page) {
      if (map.slot[t] < 0 || map.slot[t] >= int64_t(capacity) * page ||
          map.slot[t] % page) return cudaErrorInvalidValue;
      for (int j = 0; j < t; j += page)
        if (map.slot[j] == map.slot[t] && j + page > b.skip)
          return cudaErrorInvalidValue;
      for (int j = 1; j < page; ++j)
        if (map.slot[t + j] != map.slot[t] + j) return cudaErrorInvalidValue;
    }
    rc = cudaMemcpyAsync(scratch, static_cast<const char*>(b.host) + off,
                         len, cudaMemcpyHostToDevice, stream);
    if (rc != cudaSuccess) return rc;
    int n = len / 16;
    transpose_heads<true><<<(n + 255) / 256, 256, 0, stream>>>(
        static_cast<uint4*>(pool), static_cast<uint4*>(scratch), map, page,
        width / 16, b.skip, off / 16, n);
    if ((rc = cudaGetLastError()) != cudaSuccess) return rc;
    b.copies = 1;
  }
  return cudaSuccess;
}
