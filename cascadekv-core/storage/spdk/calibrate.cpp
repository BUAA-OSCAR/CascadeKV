// SPDX-License-Identifier: Apache-2.0
#include "ckv/io.h"
#include "blob.h"
#include "snapshot_format.h"
#include "../calibration.h"
#include "../cuda_probe.h"
#include <array>

namespace ckv {
using namespace calibration;

static void calibrate(Profile& p, ckv_io_t* io, BlobPool& blobs,
               const SPDKStorageAddress* map, const Plan& plan) {
  auto max_blocks = std::min(p.extent_count(),
      std::max<uint64_t>(1, pool / p.block_bytes));
  auto ids = spdk_snapshot::probe_ids(p.capacity, max_blocks,
                                      [&](auto off, auto* dst, auto n) {
                                        blobs.checkpoint(false, off, dst, n);
                                      });
  std::vector<uint64_t> blocks;
  const SPDKStorageMap mapping(p, map);
  for (auto id : ids) blocks.push_back(mapping.runtime_id(id));
  std::pair<double, double> h2d;
  {
    CudaProbe gpu;
    gpu.init(plan.opt.gpu, CudaProbe::bytes, plan.reference);
    h2d = gpu.measure(plan.reference);
  }
  CudaProbe::check(cudaDeviceReset());

  void* host;
  uint64_t region;
  if (ckv_alloc(io, plan.staging(), &host, &region))
    throw std::runtime_error("cannot allocate calibration staging");
  if (blocks.empty()) {
    // No committed KV. Temporarily borrow existing thick data blobs without
    // changing any snapshot or mapping. No record will refer to these bytes.
    std::fprintf(stderr, "ckv-calibrate: empty pool, prewriting %lu scratch blobs\n", max_blocks);
    const size_t step = plan.sizes.back();
    std::memset(host, 0xa7, step);
    for (uint64_t b = 1; b <= max_blocks; ++b) {
      for (size_t pos = 0; pos < p.block_bytes; pos += step) {
        uint64_t id;
        size_t bytes = std::min(step, p.block_bytes - pos);
        if (ckv_write(io, b, region, 0, pos, bytes, &id))
          throw std::runtime_error("calibration write failed");
        ckv_result r;
        int n;
        do { n = ckv_poll(io, &r, 1); } while (!n);
        if (n != 1 || r.status || r.request_id != id || r.completed_bytes != bytes)
          throw std::runtime_error("calibration write completion failed");
      }
      blocks.push_back(b);
    }
  } else {
    std::fprintf(stderr, "ckv-calibrate: reading %zu committed blobs, no KV writes\n",
                 blocks.size());
  }
  p.sizing = measure(plan, h2d, [&](size_t bytes, double seconds) {
    size_t sent = 0, done = 0, batches = 0;
    uint64_t cpu = 0;
    const size_t per_block = p.block_bytes / bytes;
    std::array<uint64_t, CKV_MAX_INFLIGHT> pending{};
    auto start = Clock::now();
    auto submit = [&](size_t slot) {
      const auto block = blocks[sent / per_block % blocks.size()];
      auto t = cpu_ns();
      if (ckv_read(io, block, region, slot * bytes, sent % per_block * bytes,
                   bytes, &pending[slot]))
        throw std::runtime_error("calibration read failed");
      ++sent;
      cpu += cpu_ns() - t;
    };
    for (unsigned i = 0; i < p.read_qd; ++i) submit(i);
    while (done < sent) {
      ckv_result results[CKV_IO_BURST];
      auto t = cpu_ns();
      int n = ckv_poll(io, results, CKV_IO_BURST);
      if (n < 0) throw std::runtime_error("calibration poll failed");
      if (!n) continue;
      cpu += cpu_ns() - t;
      ++batches;
      for (int j = 0; j < n; ++j) {
        const auto& r = results[j];
        auto end = pending.begin() + p.read_qd;
        auto it = std::find(pending.begin(), end, r.request_id);
        if (!r.request_id || it == end || r.status || r.completed_bytes != bytes)
          throw std::runtime_error("invalid calibration completion");
        *it = 0;
        ++done;
        if (elapsed(start) < seconds) submit(it - pending.begin());
      }
    }
    return Sample{double(done) * bytes / GiB / elapsed(start),
                  double(cpu) / done / 1e3, 1.0 + double(batches) / done};
  });
  if (ckv_free(io, region)) throw std::runtime_error("cannot free calibration staging");
  p.chunk_bytes();
}

void offline_probe(Profile& cfg, const Options& opts) {
  Plan plan(stripe, cfg.devices.size(), cfg.block_bytes, cfg.read_qd, opts);
  with_calibration_pool(cfg, [&](ckv_io_t* io, BlobPool& blobs,
                                   const SPDKStorageAddress* map) {
    calibrate(cfg, io, blobs, map, plan);
  });
}
}  // namespace ckv
