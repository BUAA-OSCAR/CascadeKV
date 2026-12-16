// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

struct MlaBlock {
  const void* host;
  const int64_t* slots;
  int64_t tokens;
  int64_t skip;
  uint64_t copies;
};

// Byte interval within the layer-major host block.
struct MlaRange {
  uint64_t offset, bytes;
};

int ScatterMla(const uint64_t* ptrs, MlaBlock* blocks, int64_t count,
               int64_t layers, int64_t width, int device, void* stream_ptr,
               void* scratch, int64_t scratch_bytes, cudaEvent_t* marks,
               const MlaRange* ranges);

int RestoreMlaTimed(const uint64_t* ptrs, MlaBlock* blocks, int64_t count,
                    int64_t layers, int64_t width, int64_t capacity, int device,
                    void* stream_ptr, void* scratch, int64_t scratch_bytes,
                    cudaEvent_t* marks, const MlaRange* ranges);

int GatherSnapshot(const uint64_t* pools, bool mla, int layers, int width,
                   int page, const uint32_t* pages, void* output,
                   cudaStream_t stream);
