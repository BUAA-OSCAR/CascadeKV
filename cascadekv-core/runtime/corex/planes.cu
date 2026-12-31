// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cstring>
#include "planes.h"

namespace cascadekv::device {
namespace {
// Pass by value so asynchronous launches never borrow host descriptors.
struct PlaneMap {
  uint64_t planes[kMaxPlanes];
  uint32_t pages[16];
};

template <bool Gather>
__global__ void MovePlanes(PlaneMap map, uint4* packed, unsigned count,
                           unsigned words, unsigned base, unsigned first,
                           unsigned end, unsigned skip_pages) {
  unsigned tile = base + blockIdx.y;
  unsigned page = tile / count;
  if (page < skip_pages) return;
  unsigned word = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned pos = tile * words + word;
  if (word >= words || pos < first || pos >= end) return;
  auto* plane = reinterpret_cast<uint4*>(map.planes[tile % count]);
  auto& item = plane[size_t(map.pages[page]) * words + word];
  if (Gather)
    packed[pos - first] = item;
  else
    item = packed[pos - first];
}
}  // namespace

int corex_planes(bool gather, const uint64_t* planes, int layers, int page,
                 int width, const int64_t* slots, void* packed, uint64_t offset,
                 uint64_t bytes, int skip, cudaStream_t stream) {
  if (!planes || !slots || !packed || layers <= 0 || layers > kMaxPlaneLayers ||
      page < 16 || 256 % page || width <= 0 || width % 16 ||
      skip < 0 || skip > 256 || skip % page ||
      ((offset | bytes | uintptr_t(packed)) & 15) || !bytes)
    return cudaErrorInvalidValue;
  const uint64_t total = uint64_t(256) * 2 * layers * width;
  if (offset >= total || bytes > total - offset || total > (1ull << 30))
    return cudaErrorInvalidValue;
  PlaneMap map{};
  unsigned count = 2 * layers;
  std::memcpy(map.planes, planes, count * sizeof(uint64_t));
  for (int i = 0; i < 256 / page; ++i) {
    auto slot = slots[i * page];
    if (slot < 0 || slot % page || slot / page > UINT32_MAX)
      return cudaErrorInvalidValue;
    map.pages[i] = slot / page;
  }
  unsigned words = page * width / 16;
  unsigned first = offset / 16, end = (offset + bytes) / 16;
  unsigned base = first / words, last = (end - 1) / words;
  dim3 grid((words + 255) / 256, last - base + 1);
  auto* buf = static_cast<uint4*>(packed);
  if (gather)
    MovePlanes<true><<<grid, 256, 0, stream>>>(
        map, buf, count, words, base, first, end, skip / page);
  else
    MovePlanes<false><<<grid, 256, 0, stream>>>(
        map, buf, count, words, base, first, end, skip / page);
  return cudaGetLastError();
}
}  // namespace cascadekv::device
