// SPDX-License-Identifier: Apache-2.0
#include "rdma_verbs.h"
#include "api.h"
#include "../device.h"
#include <cuda.h>
#include <unistd.h>
#include <chrono>
#include <cstring>
#include <system_error>
#include <vector>

namespace cascadekv::device::verbs {
namespace {
template <class T>
T* require(T* ptr, const char* what) {
  if (!ptr) throw std::system_error(errno, std::generic_category(), what);
  return ptr;
}

void driver(CUresult rc, const char* what) {
  if (rc == CUDA_SUCCESS) return;
  const char* error = nullptr;
  cuGetErrorString(rc, &error);
  throw std::runtime_error(std::string(what) + ": " +
                           (error ? error : "CUDA error"));
}

}  // namespace
Mr host_mr(ibv_pd* pd, void* ptr, size_t n) {
  return {require(ibv_reg_mr(pd, ptr, n, IBV_ACCESS_REMOTE_READ),
                  "register H2D source"),
          ibv_dereg_mr};
}

// vLLM may hand us an unaligned view into a larger CUDA allocation.
Mr gpu_mr(ibv_pd* pd, uint64_t addr, size_t bytes) {
  const uint64_t mask = sysconf(_SC_PAGESIZE) - 1;
  auto begin = addr & ~mask;
  size_t size = ((addr + bytes + mask) & ~mask) - begin;
  CUdeviceptr base;
  size_t capacity;
  driver(cuMemGetAddressRange(&base, &capacity, addr), "query KV allocation");
  if (begin < base || begin + size > base + capacity)
    throw std::invalid_argument("page-aligned DMA-BUF range (" +
                                std::to_string(size) + " bytes, page " +
                                std::to_string(mask + 1) +
                                ") exceeds the CUDA allocation (" +
                                std::to_string(capacity) + " bytes)");
  unsigned one = 1;
  driver(cuPointerSetAttribute(&one, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, addr),
         "enable GPUDirect synchronization");
  int fd = -1;
  driver(cuMemGetHandleForAddressRange(&fd, begin, size,
                                       CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0),
         "export KV pool as DMA-BUF");
  auto* mr = ibv_reg_dmabuf_mr(pd, 0, size, begin, fd, IBV_ACCESS_LOCAL_WRITE);
  int err = errno;
  close(fd);
  if (!mr)
    throw std::system_error(err, std::generic_category(),
                            "register GPU DMA-BUF");
  return {mr, ibv_dereg_mr};
}

void Loopback::stop() {
  for (auto& q : qp) {
    if (q) ibv_destroy_qp(q);
    q = nullptr;
  }
}
Loopback::~Loopback() {
  stop();
  if (cq) ibv_destroy_cq(cq);
  if (pd) ibv_dealloc_pd(pd);
  if (ctx) ibv_close_device(ctx);
}

void Loopback::open(const std::string& name) {
  std::unique_ptr<ibv_device*, decltype(&ibv_free_device_list)> list(
      require(ibv_get_device_list(nullptr), "list RDMA devices"),
      ibv_free_device_list);
  for (auto** it = list.get(); *it; ++it)
    if (name == ibv_get_device_name(*it))
      ctx = require(ibv_open_device(*it), "open RDMA device");
  if (!ctx) throw std::invalid_argument("unknown H2D NIC " + name);
  ibv_device_attr dev{};
  ibv_port_attr port{};
  check(ibv_query_device(ctx, &dev), "query RDMA device");
  check(ibv_query_port(ctx, 1, &port), "query InfiniBand port");
  if (port.state != IBV_PORT_ACTIVE || !port.lid ||
      port.link_layer != IBV_LINK_LAYER_INFINIBAND)
    throw std::runtime_error(name + " requires active InfiniBand port 1");
  pd = require(ibv_alloc_pd(ctx), "allocate protection domain");
  cq = require(ibv_create_cq(ctx, kDepth, nullptr, nullptr, 0), "create CQ");
  limit = std::min({kSegments, dev.max_sge, dev.max_sge_rd});
  int depth = std::min({16, dev.max_qp_rd_atom, dev.max_qp_init_rd_atom});
  if (limit < 2 || !depth)
    throw std::runtime_error("no vector RDMA read support");
  for (auto& q : qp) {
    ibv_qp_init_attr init{};
    init.qp_type = IBV_QPT_RC;
    init.send_cq = init.recv_cq = cq;
    init.cap.max_send_wr = kDepth;
    init.cap.max_send_sge = limit;
    init.cap.max_recv_wr = init.cap.max_recv_sge = 1;
    q = require(ibv_create_qp(pd, &init), "create local RC QP");
    ibv_qp_attr v{};
    v.qp_state = IBV_QPS_INIT;
    v.port_num = 1;
    v.qp_access_flags = IBV_ACCESS_REMOTE_READ;
    check(ibv_modify_qp(q, &v,
                        IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT |
                            IBV_QP_ACCESS_FLAGS),
          "QP INIT");
  }
  for (int i = 0; i < 2; ++i) {
    ibv_qp_attr v{};
    v.qp_state = IBV_QPS_RTR;
    v.path_mtu = port.active_mtu;
    v.dest_qp_num = qp[1 - i]->qp_num;
    v.ah_attr.dlid = port.lid;
    v.ah_attr.port_num = 1;
    v.rq_psn = 1;
    v.max_dest_rd_atomic = depth;
    v.min_rnr_timer = 12;
    check(ibv_modify_qp(qp[i], &v,
                        IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                            IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                            IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER),
          "QP RTR");
  }
  for (auto* q : qp) {
    ibv_qp_attr v{};
    v.qp_state = IBV_QPS_RTS;
    v.timeout = 14;
    v.retry_cnt = v.rnr_retry = 3;
    v.sq_psn = 1;
    v.max_rd_atomic = depth;
    check(ibv_modify_qp(q, &v,
                        IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                            IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                            IBV_QP_MAX_QP_RD_ATOMIC),
          "QP RTS");
  }
}
int Loopback::poll() {
  ibv_wc wc[32];
  int n = ibv_poll_cq(cq, 32, wc);
  if (n < 0) throw std::runtime_error("poll H2D CQ failed");
  for (int i = 0; i < n; ++i) {
    const auto& c = wc[i];
    if (c.status != IBV_WC_SUCCESS)
      throw std::runtime_error(ibv_wc_status_str(c.status));
    int q = c.qp_num == qp[0]->qp_num ? 0 : 1;
    if (c.opcode != IBV_WC_RDMA_READ || c.qp_num != qp[q]->qp_num ||
        c.wr_id <= done.seq[q] || c.wr_id > issued.seq[q])
      throw std::runtime_error("unexpected H2D completion");
    done.seq[q] = c.wr_id;
  }
  ++polls;
  empty_polls += n == 0;
  notifications += n;
  return n;
}

namespace {
template <class Ready>
void poll_until(Loopback& link, Ready ready) {
  using namespace std::chrono;
  const auto deadline = steady_clock::now() + seconds(3);
  for (unsigned i = 0; !ready(); ++i) {
    if (link.poll() == 0 && !(i & 4095) && steady_clock::now() > deadline)
      throw std::runtime_error("H2D CQ timeout");
  }
}
}  // namespace

void Loopback::wait(Fence fence) {
  poll_until(*this, [&] { return complete(fence); });
}

void Loopback::post(ibv_send_wr* wr, int count) {
  // Both QPs share the CQ. Retire only enough work to fit this chain.
  if (!fits(count)) poll_until(*this, [&] { return fits(count); });
  int lanes = count > 1 ? 2 : 1;
  for (int q = 0; q < lanes; ++q) {
    int last = q;
    for (int i = q; i < count; i += lanes) {
      wr[i].next = i + lanes < count ? wr + i + lanes : nullptr;
      last = i;
      ++issued.seq[q];
    }
    wr[last].send_flags = IBV_SEND_SIGNALED;
    wr[last].wr_id = issued.seq[q];
    ibv_send_wr* bad = nullptr;
    check(ibv_post_send(qp[q], wr + q, &bad), "post RDMA read");
  }
  reads += count;
}
void VectorRead::flush() {
  if (!count) return;
  try {
    link.post(requests, count);
  } catch (...) {
    // Quiesce any partial post before returning the source to staging.
    link.stop();
    throw;
  }
  count = 0;
}
void VectorRead::visible() {
  driver(cuFlushGPUDirectRDMAWrites(
             CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
             CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER),
         "publish GPUDirect writes");
}
void VectorRead::finish() {
  flush();
  try {
    link.wait(link.issued);
    visible();
  } catch (...) {
    link.stop();
    throw;
  }
}

// CQ success alone does not establish that the PCIe path reaches HBM.
void probe(Loopback& link, VectorRead& read) {
  constexpr size_t n = 64 * 1024;
  std::vector<unsigned char> pattern(2 * n), result(3 * n);
  for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = (i * 13 % 251) + 1;
  auto cpu = host_mr(link.pd, pattern.data(), pattern.size());
  // cudaMalloc can suballocate small buffers at 256-byte boundaries.
  // Keep the entire DMA-BUF export inside our private allocation.
  size_t page = sysconf(_SC_PAGESIZE);
  void* raw = nullptr;
  check(allocate(&raw, result.size() + page), "allocate H2D probe");
  std::unique_ptr<void, decltype(&release)> owner(raw, release);
  auto* ptr =
      reinterpret_cast<void*>((uintptr_t(raw) + page - 1) & ~(page - 1));
  auto gpu = gpu_mr(link.pd, uintptr_t(ptr), result.size());
  check(cudaMemset(ptr, 0, result.size()), "clear H2D probe");
  check(drain(nullptr), "wait for H2D probe");
  read.append(uintptr_t(pattern.data()), cpu->rkey, uintptr_t(ptr) + 2 * n,
              gpu->lkey, n);
  read.append(uintptr_t(pattern.data()) + n, cpu->rkey, uintptr_t(ptr),
              gpu->lkey, n);
  read.finish();
  check(cudaMemcpy(result.data(), ptr, result.size(), cudaMemcpyDeviceToHost),
        "read back H2D probe");
  if (std::memcmp(result.data(), pattern.data() + n, n) ||
      std::memcmp(result.data() + 2 * n, pattern.data(), n) ||
      !std::all_of(result.begin() + n, result.begin() + 2 * n,
                   [](unsigned char v) { return v == 0; }))
    throw std::runtime_error("H2D probe mismatch: check GPU/NIC PCIe path");
}
}  // namespace cascadekv::device::verbs
