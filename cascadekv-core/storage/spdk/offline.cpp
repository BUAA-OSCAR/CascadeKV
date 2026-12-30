// SPDX-License-Identifier: Apache-2.0
#include "offline.h"
#include "member_guard.h"
#include "snapshot_format.h"
#include "ckv/config.h"
#include "blob.h"
#include <spdk/env.h>
#include <algorithm>
#include <array>
#include <deque>
#include <map>

namespace ckv {
// Store maintenance is independent of any model, pool capacity or TP.
Profile store_profile(Config cfg) {
  Profile p{};
  load_devices(p, cfg);
  load_store_size(p, cfg);
  p.snapshot_core = cfg.number("snapshot_core", 1023, 0);
  p.priority = cfg.has("read_priority") && cfg.flag("read_priority");
  return p;
}

void OfflineMedia::check_blank(size_t i, uint64_t begin, uint64_t end, void* dma) {
  static const unsigned char zero[stripe]{};
  while (begin < end) {
    auto n = std::min<uint64_t>(stripe, end - begin);
    member_io(false, i, begin, dma, n);
    if (std::memcmp(dma, zero, n))
      throw std::runtime_error("unregistered nonzero data on member " +
                               std::to_string(i) + " at byte " + std::to_string(begin));
    begin += n;
  }
}

bool pristine(SnapshotDevice& device) {
  spdk_snapshot::Header heads[2]{}, empty[2]{};
  device.transfer(false, 0, heads, sizeof(heads));
  return !std::memcmp(heads, empty, sizeof(heads));
}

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
  bool readonly;
  std::unique_ptr<OfflineMedia> media;
  std::unique_ptr<void, decltype(&spdk_dma_free)> buffer{nullptr,
                                                         spdk_dma_free};
  std::vector<SPDKStorageAddress> addresses;
  std::deque<Op> pending;
  std::map<uint64_t, Page> overlay;
  // Unload while the transport, completion queue and overlay are still alive.
  std::unique_ptr<BlobPool> blobs;

  void submit(bool write, uint64_t off, void* data, size_t n,
              void* token) override {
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
      : stride(cfg.disk_bytes()),
        readonly(mode == PoolMode::Inspect),
        media(open_media(cfg)),
        addresses(cfg.extent_count()) {
    if (cfg.action == Profile::Action::Probe || cfg.formatting() ||
        cfg.action == Profile::Action::Members) {
      buffer.reset(spdk_dma_malloc(window, 4096, nullptr));
      if (!buffer) throw std::bad_alloc();
      auto verify = [&](const std::string& uuid) {
        // SPDK load/unload writes go to a private overlay under this claim.
        auto audit = cfg;
        audit.action = Profile::Action::Audit;
        audit.confirm_store = uuid;
        audit.force_format = audit.discard = false;
        audit.init_device = audit.check_zero = false;
        readonly = true;
        BlobPool::open(audit, *this, addresses.data()).reset();
        overlay.clear();
        readonly = mode == PoolMode::Inspect;
      };
      if (cfg.action == Profile::Action::Members) {
        if (readonly && !cfg.confirm_store.empty())
          throw std::logic_error("cannot repair in inspect mode");
        member::recover(cfg, *media, buffer.get(), verify);
        return;
      }
      std::printf("store_gib=%lu devices=%zu offset_mib=%lu force=%d discard=%d "
                  "init_device=%d check_zero=%d\n",
                  cfg.store_gib, cfg.devices.size(), cfg.offset_bytes >> 20,
                  cfg.force_format, cfg.discard, cfg.init_device, cfg.check_zero);
      if (cfg.init_device)
        std::fprintf(stderr, "ckv-mkfs: claiming dedicated devices. "
                             "Unrecognized data may be lost.\n");
      member::Registration registration(cfg, *media, buffer.get());
      if (cfg.force_format) verify(cfg.confirm_store);
      if (cfg.action == Profile::Action::Probe) return;
      if (readonly) throw std::logic_error("cannot format in inspect mode");
      cfg.member_uuid = catalog::detail::Editor::uuid();
      registration.publish(cfg.member_uuid, true);
      if (cfg.discard) media->discard_range();
      blobs = BlobPool::open(cfg, *this, addresses.data());
      blobs.reset();  // unload and drain the new store before committing membership
      verify(catalog::detail::hex(cfg.member_uuid));
      registration.publish(cfg.member_uuid, false);
      return;
    }
    blobs = BlobPool::open(cfg, *this, addresses.data());
    snapshot_tag = blobs->snapshot_tag;
  }
  uint64_t persistent_id(uint64_t ref) const override {
    return checked_extent(addresses.size(), ref);
  }
  uint64_t runtime_id(uint64_t id) const override {
    return checked_extent(addresses.size(), id);
  }
  void transfer(bool write, uint64_t off, void* data, size_t n) override {
    if (write && readonly) throw std::logic_error("read-only snapshot");
    blobs->checkpoint(write, off, data, n);
  }
  void block(bool write, uint64_t id, size_t pos, void* data,
             size_t n) override {
    if (!id || id > addresses.size() || (write && readonly) || !n ||
        n > window || pos >= stride || n > stride - pos)
      throw std::out_of_range("invalid offline blob transfer");
    if (!buffer) buffer.reset(spdk_dma_malloc(window, 4096, nullptr));
    if (!buffer) throw std::bad_alloc();
    if (!addresses.at(id - 1).logical)
      throw std::runtime_error("unmapped data block");
    if (write) std::memcpy(buffer.get(), data, n);
    media->transfer(write, addresses.at(id - 1).logical + pos, buffer.get(), n);
    if (!write) std::memcpy(data, buffer.get(), n);
  }
};
}  // namespace

std::unique_ptr<PoolDevice> open_pool_device(Profile& cfg, PoolMode mode) {
  if (mode == PoolMode::Create) cfg.action = Profile::Action::Create;
  return std::make_unique<OfflinePool>(cfg, mode);
}
}  // namespace ckv
