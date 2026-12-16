// SPDX-License-Identifier: Apache-2.0
// Page-major cross-layer KV DMA. No repacking or intermediate GPU allocation.
#include "cuda/cross_layer.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

namespace {
struct CopyPlan {
  std::vector<void*> dsts;
  std::vector<const void*> srcs;
  std::vector<size_t> sizes;
  std::vector<int64_t> pages;
};

int transfer(void* gpu, void* host, const int64_t* slots, int64_t layers,
             int64_t tokens, int64_t hidden_bytes, int64_t blocks,
             int64_t page_tokens, int64_t skip, int to_gpu, int device,
             void* stream_ptr, uint64_t* copies, bool batch,
             int64_t range_offset = 0, int64_t range_size = -1) {
  if (!copies) return static_cast<int>(cudaErrorInvalidValue);
  *copies = 0;
  if (!gpu || !host || !slots || layers <= 0 || tokens <= 0 ||
      hidden_bytes <= 0 || blocks <= 0 || page_tokens <= 0 || skip < 0 ||
      skip > tokens || (to_gpu != 0 && to_gpu != 1))
    return static_cast<int>(cudaErrorInvalidValue);
  const auto limit = std::numeric_limits<int64_t>::max();
  if (layers > limit / 2 || blocks > limit / page_tokens ||
      layers * 2 > limit / hidden_bytes ||
      blocks * page_tokens > limit / (layers * 2 * hidden_bytes) ||
      tokens > limit / (layers * 2 * hidden_bytes))
    return static_cast<int>(cudaErrorInvalidValue);
  const int64_t total_bytes = tokens * layers * 2 * hidden_bytes;
  if (range_size == -1) range_size = total_bytes;
  if (range_offset < 0 || range_size <= 0 || range_offset > total_bytes ||
      range_size > total_bytes - range_offset)
    return static_cast<int>(cudaErrorInvalidValue);
  // cudaStream_t(0) is a valid producing stream. Use ordered copies there.
  if (!stream_ptr) batch = false;
#if CUDART_VERSION < 13000
  if (batch) return static_cast<int>(cudaErrorNotSupported);
#endif
  // Retain descriptor capacity, not source/destination memory ownership. CUDA
  // consumes the host descriptor arrays during the API call; staging remains
  // owned by the caller until its stream completion event fires.
  thread_local CopyPlan plan;
  plan.dsts.clear();
  plan.srcs.clear();
  plan.sizes.clear();
  plan.pages.clear();
  // Validate the entire mapping before issuing any copy. Logical pages must
  // map to complete GPU pages; arbitrary physical page order is supported.
  for (int64_t i = 0; i < tokens; ++i) {
    if (slots[i] < 0 || slots[i] >= blocks * page_tokens ||
        slots[i] % page_tokens != i % page_tokens ||
        (i % page_tokens && slots[i] != slots[i - 1] + 1))
      return static_cast<int>(cudaErrorInvalidValue);
    if (to_gpu && i % page_tokens == 0 &&
        std::min(page_tokens, tokens - i) > std::max(int64_t{0}, skip - i))
      plan.pages.push_back(slots[i] / page_tokens);
  }
  // Independent copies are required by the batch API. Reject overlapping GPU
  // destinations before either mode can submit a partial transfer.
  std::sort(plan.pages.begin(), plan.pages.end());
  if (std::adjacent_find(plan.pages.begin(), plan.pages.end()) !=
      plan.pages.end())
    return static_cast<int>(cudaErrorInvalidValue);
  cudaError_t status = cudaSetDevice(device);
  if (status != cudaSuccess) return static_cast<int>(status);
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  auto* host_bytes = static_cast<char*>(host);
  auto* gpu_bytes = static_cast<char*>(gpu);
  const int64_t planes = layers * 2;
  const int64_t page_bytes = planes * page_tokens * hidden_bytes;
  auto copy = [&](char* h, char* g, int64_t bytes) {
    const int64_t begin = h - host_bytes;
    const int64_t lo = std::max(begin, range_offset);
    const int64_t hi = std::min(begin + bytes, range_offset + range_size);
    if (lo >= hi) return;
    h += lo - begin;
    g += lo - begin;
    bytes = hi - lo;
    plan.dsts.push_back(to_gpu ? g : h);
    plan.srcs.push_back(to_gpu ? h : g);
    plan.sizes.push_back(static_cast<size_t>(bytes));
  };
  for (int64_t first = skip / page_tokens * page_tokens; first < tokens;) {
    const int64_t width = std::min(page_tokens, tokens - first);
    const int64_t offset = std::max(int64_t{0}, skip - first);
    char* h = host_bytes + first * planes * hidden_bytes;
    char* g = gpu_bytes + slots[first] / page_tokens * page_bytes;
    if (width == page_tokens && offset == 0) {
      // Consecutive physical pages can share a single DMA submission.
      int64_t end = first + page_tokens;
      while (tokens - end >= page_tokens &&
             slots[end] == slots[end - page_tokens] + page_tokens)
        end += page_tokens;
      copy(h, g, (end - first) * planes * hidden_bytes);
      first = end;
    } else {
      // Partial final pages are compact on SSD/CPU; preserve cached GPU prefix
      // and bytes beyond the requested suffix instead of overwriting a page.
      for (int64_t plane = 0; plane < planes && offset < width; ++plane) {
        copy(h + (plane * width + offset) * hidden_bytes,
             g + (plane * page_tokens + offset) * hidden_bytes,
             (width - offset) * hidden_bytes);
      }
      first += width;
    }
  }
  if (plan.sizes.empty()) return static_cast<int>(cudaSuccess);
#if CUDART_VERSION >= 13000
  if (batch) {
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t first = 0;
    status = cudaMemcpyBatchAsync(plan.dsts.data(), plan.srcs.data(),
                                  plan.sizes.data(), plan.sizes.size(), &attr,
                                  &first, 1, stream);
    if (status == cudaSuccess) *copies = plan.sizes.size();
    return static_cast<int>(status);
  }
#endif
  for (size_t i = 0; i < plan.sizes.size(); ++i) {
    status = cudaMemcpyAsync(
        plan.dsts[i], plan.srcs[i], plan.sizes[i],
        to_gpu ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    ++*copies;
  }
  return static_cast<int>(cudaSuccess);
}
}  // namespace

extern "C" int cascadekv_cross_layer_dma(void* gpu, void* host,
                                         const int64_t* slots, int64_t layers,
                                         int64_t tokens, int64_t hidden_bytes,
                                         int64_t blocks, int64_t page_tokens,
                                         int64_t skip, int to_gpu, int device,
                                         void* stream_ptr, uint64_t* copies) {
  try {
    return transfer(gpu, host, slots, layers, tokens, hidden_bytes, blocks,
                    page_tokens, skip, to_gpu, device, stream_ptr, copies,
                    false);
  } catch (const std::bad_alloc&) {
    return static_cast<int>(cudaErrorMemoryAllocation);
  }
}

extern "C" int cascadekv_cross_layer_dma_batch(
    void* gpu, void* host, const int64_t* slots, int64_t layers, int64_t tokens,
    int64_t hidden_bytes, int64_t blocks, int64_t page_tokens, int64_t skip,
    int to_gpu, int device, void* stream_ptr, uint64_t* copies) {
  try {
    return transfer(gpu, host, slots, layers, tokens, hidden_bytes, blocks,
                    page_tokens, skip, to_gpu, device, stream_ptr, copies,
                    true);
  } catch (const std::bad_alloc&) {
    return static_cast<int>(cudaErrorMemoryAllocation);
  }
}

// Byte ranges intersect the physical page-major packing, including partial
// pages. Descriptor construction never reads source payload outside the range.
extern "C" int cascadekv_cross_layer_dma_range(
    void* gpu, void* host, const int64_t* slots, int64_t layers, int64_t tokens,
    int64_t hidden_bytes, int64_t blocks, int64_t page_tokens, int64_t skip,
    int to_gpu, int device, void* stream_ptr, uint64_t* copies, int64_t offset,
    int64_t size, int batch) {
  try {
    return transfer(gpu, host, slots, layers, tokens, hidden_bytes, blocks,
                    page_tokens, skip, to_gpu, device, stream_ptr, copies,
                    batch != 0, offset, size);
  } catch (const std::bad_alloc&) {
    return static_cast<int>(cudaErrorMemoryAllocation);
  }
}
