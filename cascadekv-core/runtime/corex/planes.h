// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

namespace cascadekv::device {
// SeparateKV passes one K and one V address per layer to the kernel.
constexpr int kMaxPlaneLayers = 128;
constexpr int kMaxPlanes = 2 * kMaxPlaneLayers;

// packed points at the first byte of the requested range in device memory.
// Keep the scratch or snapshot buffer alive until the stream fence.
int corex_planes(bool gather, const uint64_t* planes, int layers, int page,
                 int width, const int64_t* slots, void* packed, uint64_t offset,
                 uint64_t bytes, int skip, cudaStream_t stream);
}  // namespace cascadekv::device
