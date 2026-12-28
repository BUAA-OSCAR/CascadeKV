// SPDX-License-Identifier: Apache-2.0
#include "offline.h"
#include "blob.h"
#include <spdk/env.h>
#include <algorithm>
#include <array>
#include <deque>
#include <map>

namespace ckv {
namespace {
// Loading/unloading an SPDK Blobstore can update its superblock even for a
// reader. Keep those metadata writes private and serve subsequent reads from
// this overlay. Neither snapshots nor data on the source are ever repaired.
class OfflinePool final : public PoolDevice, private BlobDisk {
  struct Op {
    bool write;
    uint64_t offset;
    void* data;
    size_t bytes;
    void* token;
  };
  using Page = std::array<char, Snapshot::page>;
  const uint64_t stride;
  const bool readonly;
  std::unique_ptr<OfflineMedia> media;
  std::unique_ptr<void, decltype(&spdk_dma_free)> buffer{nullptr, spdk_dma_free};
  std::vector<BlobAddress> addresses;
  std::deque<Op> pending;
  std::map<uint64_t, Page> overlay;
  // Unload while the transport, completion queue and overlay are still alive.
  std::unique_ptr<BlobPool> blobs;

  void submit(bool write, uint64_t off, void* data, size_t n, void* token) override {
    pending.push_back({write, off, data, n, token});
  }
  void poll_disk() override {
    if (pending.empty()) return;
    auto op = pending.front();
    pending.pop_front();
    int error = 0;
    try {
      if (!readonly || !op.write)
        media->transfer(op.write, op.offset, op.data, op.bytes);
      if (readonly) {
        auto p = static_cast<char*>(op.data);
        for (size_t i = 0; i < op.bytes; i += Snapshot::page) {
          if (op.write) {
            std::memcpy(overlay[op.offset + i].data(), p + i, Snapshot::page);
          } else {
            auto it = overlay.find(op.offset + i);
            if (it != overlay.end())
              std::memcpy(p + i, it->second.data(), Snapshot::page);
          }
        }
      }
    } catch (const std::exception& e) {
      std::fprintf(stderr, "Blobstore transport: %s\n", e.what());
      error = -EIO;
    }
    BlobPool::complete(op.token, error);
  }

 public:
  OfflinePool(Profile& cfg, PoolMode mode)
      : stride(cfg.disk_bytes()), readonly(mode == PoolMode::Inspect),
        media(open_media(cfg)), addresses(cfg.extent_count()) {
    blobs = BlobPool::open(cfg, *this, addresses.data());
  }
  uint64_t persistent_id(uint64_t ref) const override {
    return addresses.at(ref - 1).id;
  }
  uint64_t runtime_id(uint64_t id) const override {
    return blob_ref(addresses.data(), addresses.size(), id);
  }
  void transfer(bool write, uint64_t off, void* data, size_t n) override {
    if (write && readonly) throw std::logic_error("read-only snapshot");
    blobs->checkpoint(write, off, data, n);
  }
  void block(bool write, uint64_t id, size_t pos, void* data, size_t n) override {
    if ((write && readonly) || !n || n > window || pos >= stride || n > stride - pos)
      throw std::out_of_range("invalid offline blob transfer");
    if (!buffer) buffer.reset(spdk_dma_malloc(window, 4096, nullptr));
    if (!buffer) throw std::bad_alloc();
    if (write) std::memcpy(buffer.get(), data, n);
    media->transfer(write, addresses.at(id - 1).logical + pos, buffer.get(), n);
    if (!write) std::memcpy(data, buffer.get(), n);
  }
};
}  // namespace

std::unique_ptr<PoolDevice> open_pool_device(Profile& cfg, PoolMode mode) {
  cfg.create_blobstore = mode == PoolMode::Create;
  cfg.calibration_file.clear();
  return std::make_unique<OfflinePool>(cfg, mode);
}
}  // namespace ckv
