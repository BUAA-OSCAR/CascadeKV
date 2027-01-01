// SPDX-License-Identifier: Apache-2.0
// Registered host extent -> per-stream scratch -> vLLM MLA layer pools.
#include <hip/hip_runtime.h>
#include "gpu/mla.h"
#include <cstring>

namespace {
// HIP snapshots the arguments at launch. The queue may recycle the CPU map
// immediately, even while earlier waves are still reading their own maps.
struct Map {
  uint64_t layers[64];
  int64_t slots[256];
};

// A gfx90a wave has 64 lanes. Map consecutive lanes to consecutive words
// across row boundaries so a 72-word DeepSeek row does not waste a wave.
// Only the bytes owned by this chunk may be touched, including split rows.
template <class Word, unsigned FixedWidth = 0>
__global__ void scatter(const Word* __restrict__ src, Map map,
                        unsigned tokens, unsigned skip, unsigned width,
                        unsigned first, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const unsigned stride = FixedWidth ? FixedWidth : width;
  const unsigned row = (first + i) / stride;
  const unsigned layer = row / tokens;
  const unsigned token = row - layer * tokens;
  if (token < skip) return;
  const unsigned column = first + i - row * stride;
  auto* output = reinterpret_cast<Word*>(map.layers[layer]);
  output[uint64_t(map.slots[token]) * stride + column] = src[i];
}

template <class Word, unsigned FixedWidth = 0>
hipError_t launch(void* scratch, const Map& map, const MlaBlock& b,
                  int width, MlaRange range, hipStream_t stream) {
  const auto n = unsigned(range.bytes / sizeof(Word));
  scatter<Word, FixedWidth><<<(n + 255) / 256, 256, 0, stream>>>(
      static_cast<const Word*>(scratch), map, b.tokens, b.skip,
      width / sizeof(Word), range.offset / sizeof(Word), n);
  return hipGetLastError();
}
}  // namespace

int ScatterMla(const uint64_t* ptrs, MlaBlock* blocks, int64_t count,
               int64_t layers, int64_t width, int device, void* stream_ptr,
               void* scratch, int64_t scratch_bytes, const MlaRange* ranges) {
  if (!scratch || scratch_bytes <= 0 || layers > 64 || width > 65536 ||
      width % 16 || uintptr_t(scratch) % 16)
    return hipErrorInvalidValue;
  for (int l = 0; l < layers; ++l)
    if (ptrs[l] % 16) return hipErrorInvalidValue;
  // Validate the whole batch before enqueueing any work.
  for (int64_t j = 0; j < count; ++j) {
    const auto [offset, bytes] = ranges[j];
    const auto total = uint64_t(blocks[j].tokens * layers * width);
    if (blocks[j].tokens > 256 || !bytes || offset >= total ||
        bytes > total - offset || bytes > uint64_t(scratch_bytes))
      return hipErrorInvalidValue;
  }
  auto rc = hipSetDevice(device);
  if (rc != hipSuccess) return rc;
  auto stream = static_cast<hipStream_t>(stream_ptr);
  Map map{};
  std::memcpy(map.layers, ptrs, layers * sizeof(*ptrs));
  for (int64_t j = 0; j < count; ++j) {
    auto& b = blocks[j];
    if (b.skip == b.tokens) continue;
    const auto r = ranges[j];
    std::memcpy(map.slots, b.slots, b.tokens * sizeof(*b.slots));
    // Ordering on this stream protects scratch reuse. The second stream
    // owns a distinct allocation and can copy while this kernel executes.
    rc = hipMemcpyAsync(scratch, static_cast<const char*>(b.host) + r.offset,
                        r.bytes, hipMemcpyHostToDevice, stream);
    if (rc != hipSuccess) return rc;
    if ((r.offset | r.bytes) % 16)
      rc = launch<unsigned char>(scratch, map, b, width, r, stream);
    else if (width == 1152)
      rc = launch<uint4, 72>(scratch, map, b, width, r, stream);
    else
      rc = launch<uint4>(scratch, map, b, width, r, stream);
    if (rc != hipSuccess) return rc;
    b.copies = 1;
  }
  return hipSuccess;
}
