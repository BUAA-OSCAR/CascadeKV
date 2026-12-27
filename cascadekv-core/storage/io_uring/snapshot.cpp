// SPDX-License-Identifier: Apache-2.0
#include "ckv/snapshot.h"
#include "file_blob.h"
#include <zlib.h>
#include <fcntl.h>
#include <sys/stat.h>
#include "ckv/slots.h"
#include <charconv>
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

struct FileDevice final : SnapshotDevice {
  file::Pool pool;
  const Profile profile;
  const int core;
  const std::string identity, legacy, path;
  std::vector<uint32_t> previous;
  const uint64_t stride, count, bank_bytes;
  Fd meta;
  std::vector<Fd> copies;
  // Published extents are immutable. A changed version identifies a new
  // write, even if the physical slot has been reused.
  std::vector<uint64_t> durable;
  FileDevice(const Profile& cfg, const std::string& name)
      : pool(cfg, name, true),
        profile(cfg),
        core(cfg.snapshot_core),
        identity(cfg.storage_identity()),
        legacy("uring-v2/" + file::geometry(cfg)),
        path(cfg.storage_path),
        stride(cfg.disk_bytes()),
        count(cfg.extent_count()),
        bank_bytes(Snapshot::bank_size(cfg.capacity, cfg.disk_shards())) {
    retire_threshold =
        std::max(1u, (cfg.capacity - Slots::target(cfg.capacity)) / 2);
    if (pool.fresh)
      check(mkdirat(pool.root, "metadata", 0700), "mkdir metadata");
    meta.fd =
        openat(pool.root, "metadata", O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    check(meta, "open metadata");
    for (auto path : {"snapshot_A.dat", "snapshot_B.dat"}) {
      int flags = O_RDWR | O_CLOEXEC | O_NOFOLLOW;
      if (pool.fresh) flags |= O_CREAT | O_EXCL;
      copies.emplace_back(openat(meta, path, flags, 0600), path);
      auto fd = copies.back().fd;
      if (pool.fresh) {
        check(ftruncate(fd, Snapshot::page + bank_bytes),
              "allocate checkpoint");
        check(fdatasync(fd), "sync checkpoint");
      }
      struct stat st{};
      check(fstat(fd, &st), path);
      if (!S_ISREG(st.st_mode) || st.st_nlink != 1 || st.st_uid != geteuid())
        throw std::runtime_error("invalid checkpoint file");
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
  void release_split(uint64_t ref) override {
    // No new lease can start until the metadata owner returns. Punching
    // also clears the ready words before the next acquire of this extent.
    auto off = file::split_offset(profile, profile.physical(ref) - 1);
    check(TEMP_FAILURE_RETRY(fallocate(pool.stage, FALLOC_FL_KEEP_SIZE |
          FALLOC_FL_PUNCH_HOLE, off, file::split_span(profile))), "release shared read staging");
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

  bool matches(std::string_view stored, std::string_view expected) const {
    if (stored == expected) return true;
    if (profile.format != Profile::Format::Default) return false;
    // A v2 record differs only by version and a numeric chunk field before
    // the absolute path. Match the entire binary model prefix and geometry.
    if (expected.size() < identity.size()) return false;
    auto prefix = expected.substr(0, expected.size() - identity.size());
    if (expected.substr(prefix.size()) != identity ||
        stored.substr(0, prefix.size()) != prefix)
      return false;
    stored.remove_prefix(prefix.size());
    if (stored.substr(0, legacy.size()) != legacy) return false;
    stored.remove_prefix(legacy.size());
    uint64_t chunk = 0;
    auto parsed =
        std::from_chars(stored.data(), stored.data() + stored.size(), chunk);
    return parsed.ec == std::errc{} && chunk && chunk <= stride &&
           !(chunk % 4096) &&
           stored.substr(parsed.ptr - stored.data()) == "/" + path;
  }
  uint64_t persistent_id(uint64_t id) const override {
    if (!profile.physical(id) || profile.physical(id) > count ||
        (profile.pages() && !Profile::page_tp(id >> 32)))
      throw std::runtime_error("invalid file extent or writer TP");
    return id;
  }
  uint64_t runtime_id(uint64_t id) const override { return persistent_id(id); }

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
  if (!cfg.calibration_input.empty() &&
      (device->pool.fresh || cfg.format != Profile::Format::Default)) {
    cfg.load_pool_calibration();
    if (!cfg.sizing.ssd_count)
      throw std::runtime_error("missing published calibration");
    std::fprintf(stderr, "CascadeKV calibrated new pool chunk_bytes=%lu\n", cfg.chunk_bytes());
  } else if (cfg.calibrated_pool) {
    std::fprintf(stderr, "CascadeKV reused pool calibration chunk_bytes=%lu\n", cfg.chunk_bytes());
  } else if (cfg.sizing.ssd_count) {
    std::fprintf(stderr, "CascadeKV using offline calibration, skipping probe, chunk_bytes=%lu\n",
                 cfg.chunk_bytes());
  } else {
    std::fprintf(stderr, "CascadeKV %s, using fallback chunk_bytes=%lu\n",
                 cfg.calibration_input.empty() ? "automatic calibration disabled" :
                                                 "existing pool without calibration",
                 cfg.chunk_bytes());
  }
  return device;
}

Snapshot::Snapshot(SnapshotDevice& d, uint32_t n, uint32_t copies,
                   std::string id)
    : device(d), capacity(n), shards(copies), identity(std::move(id)) {
  if (!n || !copies || copies > 64 || identity.empty() ||
      identity.size() > sizeof(Header::identity))
    throw std::invalid_argument("invalid snapshot geometry");
}

std::vector<IndexRow> Snapshot::load(const std::string&) {
  broken = true;
  generation = 0;
  std::vector<IndexRow> best;
  bool virgin = false;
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
          !static_cast<FileDevice&>(device).matches(
              {h.identity, h.identity_len}, identity))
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
      rows.push_back({r.slot,
                      r.version,
                      {r.key, r.length},
                      std::vector<uint64_t>(shards)});
      src += sizeof(r);
      for (auto& id : rows.back().extents) {
        std::memcpy(&id, src, sizeof(id));
        device.runtime_id(id);
        if (!refs.emplace(static_cast<FileDevice&>(device).profile.physical(id)).second)
          throw std::runtime_error("duplicate extent");
        src += sizeof(id);
      }
    }
    if (h.generation > generation) {
      generation = h.generation;
      best.swap(rows);
    }
  }
  if (!generation && !virgin) throw std::runtime_error("no valid A/B snapshot");
  broken = false;
  std::sort(best.begin(), best.end(),
            [](auto& a, auto& b) { return a.version < b.version; });
  // Before rebuilding the free list, supersede all stale references in the
  // other file. Until this succeeds no incoming worker may reuse any extent.
  save(best);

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
        row.key.empty() || row.key.size() > sizeof(Record::key) ||
        row.extents.size() != shards)
      throw std::runtime_error("bad snapshot row");
    Record r{row.version, row.slot, uint32_t(row.key.size()), {}};
    std::memcpy(r.key, row.key.data(), row.key.size());
    auto* dst = bytes.data() + i * stride();
    std::memcpy(dst, &r, sizeof(r));
    dst += sizeof(r);
    for (auto ref : row.extents) {
      auto tagged = device.persistent_id(ref);
      auto id = d.profile.physical(tagged);
      if (next[id - 1])
        throw std::runtime_error("duplicate extent in snapshot");
      next[id - 1] = row.version;
      if (d.durable.empty() || d.durable[id - 1] != row.version)
        sync[file::locate(id, d.stride).file] = true;
      std::memcpy(dst, &tagged, sizeof(tagged));
      dst += sizeof(id);
    }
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
