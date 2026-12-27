// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "block.h"
#include <cuda_runtime_api.h>

int gather_heads(uint64_t pool, const int64_t* slots, int page, int width,
                 void* output, cudaStream_t stream);
int restore_heads(void* pool, TransferBlock* blocks, const TransferRange* ranges,
                  int count, int page, int width, int capacity, int device,
                  cudaStream_t stream, void* scratch);
