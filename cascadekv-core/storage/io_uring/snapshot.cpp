// SPDX-License-Identifier: Apache-2.0
#include "ckv/snapshot.h"
#include "file_blob.h"
#include <zlib.h>
#include <fcntl.h>
#include <sys/stat.h>
#include "ckv/slots.h"
#include <sched.h>
#include <string_view>
#include <cstring>
#include <unordered_set>

namespace ckv {
namespace {
using namespace file;
constexpr uint64_t magic = 0x554b5646494c4501ULL;
struct Header {
  uint64_t signature, generation;
  uint32_t count, identity_len, payload_crc, header_crc;
  char identity[Snapshot::page - 32];
};
struct Record {
  uint64_t version;
  uint32_t slot, length;
  char key[120];
};
static_assert(sizeof(Header) == Snapshot::page &&
              sizeof(Record) == Snapshot::row_size);
uint32_t checksum(const void* p, size_t n) {
  return crc32_z(0, static_cast<const Bytef*>(p), n);
}
uint32_t seal(Header h) {
  h.header_crc = 0;
  return checksum(&h, sizeof(h));
}

#ifdef CKV_POOL_OFFLINE
using FileBase = PoolDevice;
#else
using FileBase = SnapshotDevice;
#endif
struct FileDevice final : FileBase {
  file::Pool pool;
  const Profile profile;
  const int core;
  std::vector<uint32_t> previous;
  const uint64_t stride, count, bank_bytes;
  Fd meta;
  std::vector<Fd> copies;
  // Published extents are immutable. A changed version identifies a new
  // write, even if the physical slot has been reused.
  std::vector<uint64_t> durable;
  FileDevice(Profile& cfg, const std::string& name,
             PoolMode mode = PoolMode::Live)
      : pool(cfg, name, true, mode),
        profile(cfg),
        core(cfg.snapshot_core),
        stride(cfg.disk_bytes()),
        count(cfg.extent_count()),
        bank_bytes(Snapshot::bank_size(cfg.capacity)) {
    retire_threshold =
        std::max(1u, (cfg.capacity - Slots::target(cfg.capacity)) / 2);
    if (pool.fresh)
      check(mkdirat(pool.root, "metadata", 0700), "mkdir metadata");
    meta.fd =
        openat(pool.root, "metadata", O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    check(meta, "open metadata");
    pool.access.directory(meta);
    for (auto path : {"snapshot_A.dat", "snapshot_B.dat"}) {
      int flags = (mode == PoolMode::Inspect ? O_RDONLY : O_RDWR) | O_CLOEXEC |
                  O_NOFOLLOW;
      if (pool.fresh) flags |= O_CREAT | O_EXCL;
      copies.emplace_back(openat(meta, path, flags, 0600), path);
      auto fd = copies.back().fd;
      if (pool.fresh) {
        check(ftruncate(fd, Snapshot::page + bank_bytes),
              "allocate checkpoint");
        check(fdatasync(fd), "sync checkpoint");
      }
      pool.access.regular(fd, path);
    }
    if (pool.fresh) {
      // A service may shut down before the first model joins. Distinguish
      // a virgin pool from two corrupt snapshots without trusting zeroes.
      Header virgin{};
      virgin.signature = magic;
      virgin.header_crc = seal(virgin);
      transfer(true, 0, &virgin, sizeof(virgin));
      check(fsync(meta), "sync metadata directory");
      check(fsync(pool.root), "sync pool directory");
    }
  }
#ifdef CKV_POOL_OFFLINE
  void block(bool write, uint64_t id, size_t pos, void* data,
             size_t n) override {
    pool.offline_io(profile, write, id, pos, data, n);
  }
#endif
  void release_split(uint64_t ref) override {
    // No new lease can start until the metadata owner returns. Punching
    // also clears the ready words before the next acquire of this extent.
    auto off = file::split_offset(profile, profile.physical(ref) - 1);
    check(TEMP_FAILURE_RETRY(
              fallocate(pool.stage, FALLOC_FL_KEEP_SIZE | FALLOC_FL_PUNCH_HOLE,
                        off, split_span(profile))),
          "release shared read staging");
  }
  void start_checkpoint() override {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(core, &mask);
    check(sched_setaffinity(0, sizeof(mask), &mask), "pin file checkpointer");
  }
  bool retire(std::vector<uint32_t>& batch) override {
    // A/B recovery may use either generation. Wait for both to omit the slot.
    batch.swap(previous);
    return !previous.empty();
  }

  uint64_t persistent_id(uint64_t id) const override {
    if (!profile.physical(id) || profile.physical(id) > count ||
        (profile.pages() && !Profile::page_tp(Profile::writer_tp(id))))
      throw std::runtime_error("invalid file extent or writer TP");
    return id;
  }
  uint64_t runtime_id(uint64_t id) const override {
    // Older page snapshots packed TP above a 32-bit ID. Their high byte
    // is always zero, which is never a valid new page writer.
    if (profile.pages() && !Profile::writer_tp(id) &&
        Profile::page_tp(id >> 32))
      id = Profile::pack_extent(id >> 32, uint32_t(id));
    return persistent_id(id);
  }

  // Map the two header pages and two logical banks to independent files.
  void transfer(bool write, uint64_t off, void* buf, size_t size) override {
    const bool head = off < 2 * Snapshot::page;
    const auto index =
        head ? off / Snapshot::page : (off - 2 * Snapshot::page) / bank_bytes;
    const int fd = copies.at(index);
    off_t offset = head ? 0 : Snapshot::page;
    auto* dst = static_cast<char*>(buf);
    while (size) {
      auto n =
          write ? pwrite(fd, dst, size, offset) : pread(fd, dst, size, offset);
      if (n < 0 && errno == EINTR) continue;
      if (n < 0) check(-1, "checkpoint I/O");
      if (!n) {
        if (write) throw std::runtime_error("short checkpoint write");
        throw std::out_of_range("truncated checkpoint");
      }
      dst += n;
      size -= n;
      offset += n;
    }
    if (write) check(fdatasync(fd), "persist checkpoint");
  }
};
}  // namespace

std::unique_ptr<SnapshotDevice> open_snapshot_device(Profile& cfg,
                                                     const std::string& name) {
  auto device = std::make_unique<FileDevice>(cfg, name);
  std::fprintf(stderr, "CascadeKV io_uring layout=%s ranks=%u block_bytes=%lu disk_bytes=%lu\n",
               cfg.pages() ? "page" : "mla", cfg.ranks, cfg.block_bytes, cfg.disk_bytes());
  if (!cfg.calibration_input.empty()) {
    file::load_pool_calibration(cfg, device->pool.root, device->pool.access);
    if (!cfg.sizing.ssd_count)
      throw std::runtime_error("missing published calibration");
    std::fprintf(stderr, "CascadeKV calibrated pool chunk_bytes=%lu\n", cfg.chunk_bytes());
  } else if (cfg.calibrated_pool) {
    std::fprintf(stderr, "CascadeKV reused pool calibration chunk_bytes=%lu\n", cfg.chunk_bytes());
  } else if (cfg.sizing.ssd_count) {
    std::fprintf(stderr, "CascadeKV using offline calibration, skipping probe, chunk_bytes=%lu\n",
                 cfg.chunk_bytes());
  } else {
    std::fprintf(stderr, "CascadeKV automatic calibration disabled, using fallback chunk_bytes=%lu\n",
                 cfg.chunk_bytes());
  }
  return device;
}

Snapshot::Snapshot(SnapshotDevice& d, uint32_t n, std::string id)
    : device(d), capacity(n), identity(std::move(id)) {
  if (!n || identity.empty() || identity.size() > sizeof(Header::identity))
    throw std::invalid_argument("invalid snapshot geometry");
}

#ifdef CKV_POOL_OFFLINE
std::unique_ptr<PoolDevice> open_pool_device(Profile& cfg, PoolMode mode) {
  return std::make_unique<FileDevice>(cfg, "offline", mode);
}

bool pristine(SnapshotDevice& device) {
  Header a{}, b{}, empty{}, virgin{};
  virgin.signature = magic;
  virgin.header_crc = seal(virgin);
  device.transfer(false, 0, &a, sizeof(a));
  device.transfer(false, Snapshot::page, &b, sizeof(b));
  return !std::memcmp(&a, &virgin, sizeof(a)) &&
         !std::memcmp(&b, &empty, sizeof(b));
}

#endif

std::vector<IndexRow> Snapshot::load(std::string* inspect_prefix) {
  broken = true;
  generation = 0;
  std::vector<IndexRow> best;
  bool virgin = false;
  unsigned valid_banks = 0;
  bool upgrade = false;
  for (unsigned i = 0; i < 2; ++i) {
    Header h{};
    std::vector<char> payload;
    try {
      device.transfer(false, i * page, &h, page);
      if (!i && h.signature == magic && !h.generation && !h.count &&
          !h.identity_len && h.header_crc == seal(h))
        virgin = true;
      if (h.signature != magic || !h.generation || h.generation % 2 != i ||
          h.header_crc != seal(h))
        continue;
      if (h.identity_len > sizeof(h.identity) ||
          !matches({h.identity, h.identity_len}, inspect_prefix))
        throw std::runtime_error(
            "mismatched model or io_uring storage geometry");
      if (h.count > capacity) continue;
      payload.resize(padded(h.count));
      if (!payload.empty())
        device.transfer(false, bank(h.generation), payload.data(),
                        payload.size());
    } catch (const std::out_of_range&) {
      continue;
    }
    if (checksum(payload.data(), payload.size()) != h.payload_crc) continue;
    bool legacy = false;
    std::vector<IndexRow> rows;
    std::unordered_set<std::string> keys;
    std::unordered_set<uint64_t> refs;
    std::vector<bool> taken(capacity);
    for (unsigned k = 0; k < h.count; ++k) {
      Record r;
      auto* src = payload.data() + k * stride();
      std::memcpy(&r, src, sizeof(r));
      if (!r.version || r.version == UINT64_MAX || r.slot >= capacity ||
          taken[r.slot] || !r.length || r.length > sizeof(r.key) ||
          !keys.emplace(r.key, r.length).second)
        throw std::runtime_error("bad checkpoint record");
      taken[r.slot] = true;
      uint64_t id;
      std::memcpy(&id, src + sizeof(r), sizeof(id));
      const auto decoded = device.runtime_id(id);
      legacy |= decoded != id;
      id = decoded;
      if (!refs.emplace(static_cast<FileDevice&>(device).profile.physical(id))
               .second)
        throw std::runtime_error("duplicate extent");
      rows.push_back({r.slot, r.version, {r.key, r.length}, id});
    }
    ++valid_banks;
    if (h.generation > generation) {
      generation = h.generation;
      best.swap(rows);
      upgrade = legacy;
    }
  }
  degraded = valid_banks < 2 && !(generation == 1 && virgin);
  if (device.strict_check && degraded)
    throw std::runtime_error("degraded file snapshot banks");
  if (!generation && !virgin) throw std::runtime_error("no valid A/B snapshot");
  broken = false;
  std::sort(best.begin(), best.end(),
            [](auto& a, auto& b) { return a.version < b.version; });
  // Before rebuilding the free list, supersede all stale references in the
  // other file. Until this succeeds no incoming worker may reuse any extent.
  if (!inspect_prefix) {
    save(best);
    // A legacy winner still occupies the other bank. Replace it only after
    // the new generation is durable. After interruption the usual save above
    // finishes the upgrade from the surviving new bank. No KV data is copied.
    if (upgrade) {
      save(best);
      std::fprintf(stderr, "CascadeKV upgraded io_uring page snapshot tags\n");
    }
  }

  return best;
}

void Snapshot::save(const std::vector<IndexRow>& rows) {
  if (broken || generation == UINT64_MAX || rows.size() > capacity)
    throw std::runtime_error("checkpoint unavailable");
  auto& d = static_cast<FileDevice&>(device);
  std::vector<char> bytes(padded(rows.size()));
  std::vector<bool> sync(d.pool.files.size());
  std::vector<uint64_t> next(d.count);
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto& row = rows[i];
    if (!row.version || row.version == UINT64_MAX || row.slot >= capacity ||
        row.key.empty() || row.key.size() > sizeof(Record::key) || !row.extent)
      throw std::runtime_error("bad snapshot row");
    Record r{row.version, row.slot, uint32_t(row.key.size()), {}};
    std::memcpy(r.key, row.key.data(), row.key.size());
    auto* dst = bytes.data() + i * stride();
    std::memcpy(dst, &r, sizeof(r));
    auto tagged = device.persistent_id(row.extent);
    auto id = d.profile.physical(tagged);
    if (next[id - 1]) throw std::runtime_error("duplicate extent in snapshot");
    next[id - 1] = row.version;
    if (d.durable.empty() || d.durable[id - 1] != row.version)
      sync[file::locate(id, d.stride).file] = true;
    std::memcpy(dst + sizeof(r), &tagged, sizeof(tagged));
  }
  Header h{magic,
           generation + 1,
           uint32_t(rows.size()),
           uint32_t(identity.size()),
           checksum(bytes.data(), bytes.size()),
           0,
           {}};
  std::memcpy(h.identity, identity.data(), identity.size());
  h.header_crc = seal(h);
  broken = true;
  for (size_t i = 0; i < sync.size(); ++i)
    if (sync[i]) check(fdatasync(d.pool.files[i]), "sync data before snapshot");
  const auto target = (h.generation % 2) * page;
  Header zero{};
  device.transfer(true, target, &zero, page);
  if (!bytes.empty())
    device.transfer(true, bank(h.generation), bytes.data(), bytes.size());
  device.transfer(true, target, &h, page);
  d.durable.swap(next);
  generation = h.generation;
  broken = false;
}
}  // namespace ckv
