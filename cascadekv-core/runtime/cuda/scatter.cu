// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

#include "cuda/mla.h"

namespace {
// Kernel arguments are passed by value, so no device-side mapping or
// per-command host metadata needs to survive the launch.
struct PageMap {
  uint64_t layers[64];
  int64_t slots[256];
};

__global__ void ScatterRows(const uint4* src, PageMap map, int tokens, int skip,
                            int words, int base_layer, int first, int end) {
  // Eight warps handle eight rows. Each warp copies one latent vector.
  int row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row < skip || row >= tokens) return;
  int layer = base_layer + blockIdx.y;
  int start = (layer * tokens + row) * words;
  if (start >= end || start + words <= first) return;
  auto* out =
      reinterpret_cast<uint4*>(map.layers[layer]) + map.slots[row] * words;
  // Stripe boundaries can split a latent vector. Neighboring streams own
  // disjoint words even when they scatter into the same destination row.
  const int lane = threadIdx.x % 32;
  if (start < first || start + words > end) {
    for (int i = max(start, first) + lane; i < min(start + words, end); i += 32)
      out[i - start] = src[i - first];
    return;
  }
  auto* in = src + (start - first);
  // BF16 MLA has 576 elements per row. Issue independent vector loads
  // before storing, avoiding three dependent iterations on the common path.
  if (words == 72) {
    uint4 a = in[lane], b = in[lane + 32];
    uint4 c{};
    if (lane < 8) c = in[lane + 64];
    out[lane] = a;
    out[lane + 32] = b;
    if (lane < 8) out[lane + 64] = c;
  } else {
    for (int i = lane; i < words; i += 32) out[i] = in[i];
  }
}
}  // namespace

int ScatterMla(const uint64_t* ptrs, MlaBlock* blocks, int64_t count,
               int64_t layers, int64_t width, int device, void* stream_ptr,
               void* scratch, int64_t scratch_bytes, cudaEvent_t* marks,
               const MlaRange* ranges) {
  if (layers > 64 || width > 65536 || width % 16 ||
      reinterpret_cast<uintptr_t>(scratch) % 16)
    return cudaErrorInvalidValue;
  for (int64_t i = 0; i < layers; ++i)
    if (ptrs[i] % 16) return cudaErrorInvalidValue;
  for (int64_t i = 0; i < count; ++i) {
    auto total = uint64_t(blocks[i].tokens * layers * width);
    auto [offset, bytes] = ranges[i];
    if (blocks[i].tokens > 256 || !bytes || (offset | bytes) % 16 ||
        offset >= total || bytes > total - offset ||
        int64_t(bytes) > scratch_bytes)
      return cudaErrorInvalidValue;
  }

  auto status = cudaSetDevice(device);
  if (status != cudaSuccess) return status;
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  PageMap mapping{};
  std::memcpy(mapping.layers, ptrs, layers * sizeof(uint64_t));
  for (int64_t i = 0; i < count; ++i) {
    auto& block = blocks[i];
    if (block.skip == block.tokens) continue;
    std::memcpy(mapping.slots, block.slots, block.tokens * sizeof(int64_t));
    // Same-stream ordering protects the scratch slot across blocks. Each
    // active load stream has a separate slot, even with multiple batches.
    if (marks) {
      status = cudaEventRecord(marks[3 * i + 0], stream);
      if (status != cudaSuccess) return status;
    }
    auto [offset, bytes] = ranges[i];
    auto src = static_cast<const char*>(block.host) + offset;
    status =
        cudaMemcpyAsync(scratch, src, bytes, cudaMemcpyHostToDevice, stream);
    if (status != cudaSuccess) return status;
    if (marks) {
      status = cudaEventRecord(marks[3 * i + 1], stream);
      if (status != cudaSuccess) return status;
    }
    int layer_bytes = block.tokens * width;
    int base = offset / layer_bytes, last = (offset + bytes - 1) / layer_bytes;
    ScatterRows<<<dim3((block.tokens + 7) / 8, last - base + 1), 256, 0,
                  stream>>>(static_cast<const uint4*>(scratch), mapping,
                            block.tokens, block.skip, width / 16, base,
                            offset / 16, (offset + bytes) / 16);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    if (marks) {
      status = cudaEventRecord(marks[3 * i + 2], stream);
      if (status != cudaSuccess) return status;
    }
    block.copies = 1;
  }
  return cudaSuccess;
}

namespace {
struct SnapshotMap {
  uint64_t pools[64];
  uint32_t pages[16];
};
template <bool MLA>
__global__ void GatherPages(SnapshotMap input, int words, uint4* output) {
  // NHD tiles contain an entire cross-layer page. MLA tiles contain a
  // single layer of a page, in the same order as ScatterRows.
  int layer = MLA ? blockIdx.z : 0;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= words) return;
  auto src = reinterpret_cast<const uint4*>(input.pools[layer]);
  size_t source = static_cast<size_t>(input.pages[blockIdx.y]) * words;
  size_t dest = (layer * gridDim.y + blockIdx.y) * words;
  output[dest + i] = src[source + i];
}
}  // namespace
int GatherSnapshot(const uint64_t* pools, bool mla, int layers, int width,
                   int page, const uint32_t* pages, void* output,
                   cudaStream_t stream) {
  if ((mla && layers > 64) || page < 16 || 256 % page || width % 16)
    return cudaErrorInvalidValue;
  SnapshotMap input{};
  std::memcpy(input.pools, pools, (mla ? layers : 1) * sizeof(uint64_t));
  std::memcpy(input.pages, pages, (256 / page) * sizeof(uint32_t));
  int words = width / 16 * page * (mla ? 1 : layers * 2);
  dim3 grid((words + 255) / 256, 256 / page, mla ? layers : 1);
  if (mla)
    GatherPages<true>
        <<<grid, 256, 0, stream>>>(input, words, static_cast<uint4*>(output));
  else
    GatherPages<false>
        <<<grid, 256, 0, stream>>>(input, words, static_cast<uint4*>(output));
  return cudaGetLastError();
}
