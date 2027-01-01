// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

extern "C" int cascadekv_cross_layer_dma(void* gpu, void* host,
                                         const int64_t* slots, int64_t layers,
                                         int64_t tokens, int64_t hidden_bytes,
                                         int64_t blocks, int64_t page_tokens,
                                         int64_t skip, int to_gpu, int device,
                                         void* stream_ptr, uint64_t* copies);

extern "C" int cascadekv_cross_layer_dma_batch(
    void* gpu, void* host, const int64_t* slots, int64_t layers, int64_t tokens,
    int64_t hidden_bytes, int64_t blocks, int64_t page_tokens, int64_t skip,
    int to_gpu, int device, void* stream_ptr, uint64_t* copies);

extern "C" int cascadekv_cross_layer_dma_range(
    void* gpu, void* host, const int64_t* slots, int64_t layers, int64_t tokens,
    int64_t hidden_bytes, int64_t blocks, int64_t page_tokens, int64_t skip,
    int to_gpu, int device, void* stream_ptr, uint64_t* copies, int64_t offset,
    int64_t size, int batch);
