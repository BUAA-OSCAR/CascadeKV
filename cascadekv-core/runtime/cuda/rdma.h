// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../executor.h"

namespace cascadekv::device {
bool rdma_pipelined(const Rdma& dma);
void rdma_run(const Transfer&, Stream, const JobQueue&);
std::shared_ptr<Rdma> open_rdma(const Geometry&, const Layout&, HostBuffers);
int rdma_restore(Rdma& dma, TransferBlock* blocks, const TransferRange* ranges,
                 int count, Stream stream) noexcept;
}  // namespace cascadekv::device
