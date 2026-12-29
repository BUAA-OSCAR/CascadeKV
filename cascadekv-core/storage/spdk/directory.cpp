// SPDX-License-Identifier: Apache-2.0
#include "directory.h"
#include "snapshot_format.h"
#include <spdk/blob.h>
#include <sys/random.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <map>
#include <set>
#include <system_error>

extern "C" uint64_t ckv_blob_first_lba(struct spdk_blob*);

namespace ckv::catalog {
std::string identity(const Profile& p) {
  std::string s = "ckv-directory-v2/" + std::to_string(p.store_gib) + "/" +
                  std::to_string(p.offset_bytes);
  for (auto& dev : p.devices) s += "/" + dev;
  return s;
}
namespace {
using Action = Profile::Action;
using UUID = std::array<unsigned char, 16>;
using Id = uint64_t;
using Bytes = std::vector<unsigned char>;
constexpr size_t page = Snapshot::page, bank = snapshot_offset;
constexpr uint64_t root_magic = 0x32524944564b4343ull;
constexpr uint64_t pool_magic = 0x324c4f50564b4343ull;
struct Header {
  uint64_t magic, epoch;
  UUID store;
  uint32_t count, payload_crc, header_crc, version;
};
struct Entry {
  UUID uuid;
  Id meta;
  uint64_t stride, capacity;
  char name[96], layout[80];
};
struct Descriptor {
  uint64_t magic;
  UUID store, uuid;
  uint64_t stride, capacity;
  uint32_t count, checksum;
  char layout[80];
};
static_assert(sizeof(Header) == 48 && sizeof(Entry) == 216 && sizeof(Descriptor) == 144);
constexpr size_t limit = (bank - page) / sizeof(Entry);
void check(bool b, const char* msg) {
  if (!b) throw std::runtime_error(msg);
}
UUID uuid() {
  UUID v{};
  check(getrandom(v.data(), v.size(), 0) == ssize_t(v.size()), "getrandom failed");
  v[6] = (v[6] & 15) | 64;
  v[8] = (v[8] & 63) | 128;
  return v;
}
std::string hex(const UUID& v) {
  const char* digits = "0123456789abcdef";
  std::string result;
  for (auto c : v) {
    result += digits[c >> 4];
    result += digits[c & 15];
  }
  return result;
}
uint64_t containers(uint64_t capacity, uint64_t stride) {
  check(capacity && capacity <= INT32_MAX && stride && stride <= cluster &&
        !(stride % page), "bad pool geometry");
  check(Snapshot::reserved(capacity, stripe) <= cluster - snapshot_offset,
        "pool index exceeds metadata blob");
  auto n = 1 + (capacity - 1) / (cluster / stride);
  check(n <= (bank - page) / sizeof(Id), "pool descriptor too large");
  return n;
}
size_t aligned(size_t n) { return (n + page - 1) / page * page; }

struct Completion {
  bool ready = false;
  int error = 0;
  Id id = SPDK_BLOBID_INVALID;
  spdk_blob* blob = nullptr;
  static void done(void* ctx, int rc) {
    auto& c = *static_cast<Completion*>(ctx);
    c.ready = true;
    c.error = rc;
  }
  static void created(void* ctx, Id id, int rc) {
    static_cast<Completion*>(ctx)->id = id;
    done(ctx, rc);
  }
  static void opened(void* ctx, spdk_blob* b, int rc) {
    static_cast<Completion*>(ctx)->blob = b;
    done(ctx, rc);
  }
  void wait(const Poll& poll) {
    while (!ready) poll();
    if (error) throw std::system_error(-error, std::generic_category(), "SPDK catalog");
  }
};

struct Directory {
  const Profile& cfg;
  spdk_blob_store* bs;
  const Poll& poll;
  const Transfer& io;
  std::map<Id, uint64_t> addresses;
  std::set<uint64_t> locations;
  std::set<Id> referenced;
  Id root = SPDK_BLOBID_INVALID;
  Header header{};
  std::vector<Entry> entries;
  unsigned active = 0;
  bool degraded = false;

  Directory(const Profile& p, spdk_blob_store* store, const Poll& fn, const Transfer& rw)
      : cfg(p), bs(store), poll(fn), io(rw) {}
  void remember(Id id, uint64_t off) {
    check(off && off % cluster == 0 && off / cluster < cfg.store_gib &&
          locations.insert(off).second && addresses.emplace(id, off).second,
          "invalid or overlapping thick blob");
  }
  Id allocate() {
    spdk_blob_opts opts{};
    spdk_blob_opts_init(&opts, sizeof(opts));
    opts.num_clusters = 1;
    opts.use_extent_table = false;
    opts.clear_method = BLOB_CLEAR_WITH_NONE;
    Completion c, o, close;
    spdk_bs_create_blob_ext(bs, &opts, Completion::created, &c);
    c.wait(poll);
    spdk_bs_open_blob(bs, c.id, Completion::opened, &o);
    o.wait(poll);
    auto off = ckv_blob_first_lba(o.blob) * page;
    spdk_blob_close(o.blob, Completion::done, &close);
    close.wait(poll);
    remember(c.id, off);
    return c.id;
  }
  void release(Id id) {
    Completion c;
    spdk_bs_delete_blob(bs, id, Completion::done, &c);
    c.wait(poll);
  }
  void claim(Id id) {
    check(addresses.count(id) && referenced.insert(id).second,
          "missing or multiply referenced blob");
  }
  // Header is the commit record. Write only the inactive copy first.
  bool read(unsigned slot, Header& h, std::vector<Entry>& rows) {
    auto off = addresses.at(root) + bank * slot;
    std::array<unsigned char, page> buf{};
    io(false, off, buf.data(), page);
    std::memcpy(&h, buf.data(), sizeof(h));
    auto sum = h.header_crc;
    h.header_crc = 0;
    if (h.magic != root_magic || h.version != 2 || !h.epoch || h.count > limit ||
        h.store == UUID{} || sum != spdk_snapshot::crc(&h, sizeof(h))) return false;
    h.header_crc = sum;
    Bytes payload(aligned(h.count * sizeof(Entry)));
    if (!payload.empty()) io(false, off + page, payload.data(), payload.size());
    if (spdk_snapshot::crc(payload.data(), payload.size()) != h.payload_crc) return false;
    rows.resize(h.count);
    if (h.count) std::memcpy(rows.data(), payload.data(), h.count * sizeof(Entry));
    return true;
  }
  void load() {
    Completion c;
    spdk_bs_get_super(bs, Completion::created, &c);
    c.wait(poll);
    root = c.id;
    claim(root);
    Header other{};
    std::vector<Entry> alt;
    bool a = read(0, header, entries), b = read(1, other, alt);
    check(a || b, "both directory copies invalid");
    if (a && b) {
      check(header.store == other.store, "directory UUID mismatch");
      if (header.epoch == other.epoch)
        check(header.count == other.count && header.payload_crc == other.payload_crc,
              "divergent directory copies");
    }
    degraded = !a || !b || header.epoch != other.epoch;
    if (!a || (b && other.epoch > header.epoch)) {
      active = 1;
      header = other;
      entries.swap(alt);
    }
    if (degraded) std::fprintf(stderr, "ckv: degraded directory, using generation %lu\n", header.epoch);
  }
  void publish() {
    check(entries.size() <= limit && header.epoch < UINT64_MAX, "directory full");
    Bytes payload(aligned(entries.size() * sizeof(Entry)));
    if (!entries.empty()) std::memcpy(payload.data(), entries.data(), entries.size() * sizeof(Entry));
    header = {root_magic, header.epoch + 1, header.store, uint32_t(entries.size()),
              spdk_snapshot::crc(payload.data(), payload.size()), 0, 2};
    header.header_crc = spdk_snapshot::crc(&header, sizeof(header));
    std::array<unsigned char, page> buf{};
    std::memcpy(buf.data(), &header, sizeof(header));
    for (auto i : {1 - active, active}) {
      auto off = addresses.at(root) + i * bank;
      if (!payload.empty()) io(true, off + page, payload.data(), payload.size());
      io(true, off, buf.data(), page);
      Header h{};
      std::vector<Entry> copy;
      check(read(i, h, copy) && !std::memcmp(&h, &header, sizeof(h)),
            "directory readback failed");
    }
  }
  void format() {
    root = allocate();
    header.store = uuid();
    publish();
    Completion c;
    spdk_bs_set_super(bs, root, Completion::done, &c);
    c.wait(poll);
    std::printf("formatted store=%s size=%lu GiB\n", hex(header.store).c_str(), cfg.store_gib);
  }
  void create() {
    auto n = containers(cfg.capacity, cfg.disk_bytes());
    check(entries.size() < limit && n + 1 <= spdk_bs_free_cluster_count(bs),
          "not enough space for pool and metadata");
    Entry e{uuid(), allocate(), cfg.disk_bytes(), cfg.capacity, {}, {}};
    check(cfg.shape_id().size() < sizeof(e.layout), "layout name too long");
    std::snprintf(e.name, sizeof(e.name), "%s", cfg.pool_name.c_str());
    std::snprintf(e.layout, sizeof(e.layout), "%s", cfg.shape_id().c_str());
    Bytes buf(page + aligned(n * sizeof(Id)));
    Descriptor d{pool_magic, header.store, e.uuid, e.stride, e.capacity, uint32_t(n), 0, {}};
    std::memcpy(d.layout, e.layout, sizeof(d.layout));
    for (size_t i = 0; i < n; ++i) {
      Id id = allocate();
      std::memcpy(buf.data() + page + sizeof(id) * i, &id, sizeof(id));
    }
    std::memcpy(buf.data(), &d, sizeof(d));
    d.checksum = spdk_snapshot::crc(buf.data(), buf.size());
    std::memcpy(buf.data(), &d, sizeof(d));
    auto base = addresses.at(e.meta);
    io(true, base, buf.data(), buf.size());
    std::array<unsigned char, 2 * page> empty{};
    io(true, base + snapshot_offset, empty.data(), empty.size());
    entries.push_back(e);
    // Verify before the new entry becomes reachable.
    descriptor(e);
    publish();
  }
  std::vector<Id> descriptor(const Entry& e) {
    claim(e.meta);
    auto n = containers(e.capacity, e.stride);
    Bytes buf(page + aligned(n * sizeof(Id)));
    io(false, addresses.at(e.meta), buf.data(), buf.size());
    Descriptor d{};
    std::memcpy(&d, buf.data(), sizeof(d));
    auto checksum = d.checksum;
    d.checksum = 0;
    std::memcpy(buf.data(), &d, sizeof(d));
    check(d.magic == pool_magic && d.store == header.store && d.uuid == e.uuid &&
          d.capacity == e.capacity && d.stride == e.stride && d.count == n &&
          !std::memcmp(d.layout, e.layout, sizeof(e.layout)) &&
          spdk_snapshot::crc(buf.data(), buf.size()) == checksum,
          "invalid pool descriptor or blob list");
    std::vector<Id> ids(n);
    std::memcpy(ids.data(), buf.data() + page, n * sizeof(Id));
    for (auto id : ids) claim(id);
    return ids;
  }
  Id select(SPDKStorageAddress* map, std::string& tag) {
    load();
    std::set<std::string> names;
    std::set<UUID> uuids;
    size_t selected = entries.size();
    std::vector<Id> ids;
    for (size_t i = 0; i < entries.size(); ++i) {
      const auto& e = entries[i];
      check(e.name[0] && !e.name[sizeof(e.name) - 1] && e.layout[0] &&
            !e.layout[sizeof(e.layout) - 1] && names.insert(e.name).second &&
            e.uuid != UUID{} && uuids.insert(e.uuid).second, "bad directory entry");
      auto data = descriptor(e);
#ifdef CKV_POOL_OFFLINE
      if (cfg.action == Action::List)
        std::printf("pool=%s uuid=%s layout=%s capacity=%lu block_bytes=%lu blobs=%zu\n",
                    e.name, hex(e.uuid).c_str(), e.layout, e.capacity, e.stride, data.size());
#endif
      if (e.name == cfg.pool_name) {
        selected = i;
        ids = std::move(data);
      }
    }
#ifdef CKV_POOL_OFFLINE
    const auto orphans = addresses.size() - referenced.size();
    const bool maintenance = cfg.action == Action::Audit ||
        cfg.action == Action::Repair || cfg.action == Action::Reclaim;
    if (cfg.action == Action::List || cfg.action == Action::Check || maintenance || orphans)
      std::printf("store=%s generation=%lu pools=%zu free_gib=%lu orphans=%zu\n",
                  hex(header.store).c_str(), header.epoch, entries.size(),
                  spdk_bs_free_cluster_count(bs), orphans);
    if (cfg.action == Action::List) return SPDK_BLOBID_INVALID;
    if (maintenance) {
      // All descriptors, blob references and locations were validated above.
      // Do not free any data until both directory copies are healthy.
      if (cfg.action == Action::Audit) {
        check(!degraded && !orphans, "directory needs attention");
      } else {
        check(cfg.confirm_store == hex(header.store), "store UUID does not match");
        if (cfg.action == Action::Repair) {
          if (degraded) publish();
          std::printf("directory %s generation=%lu orphans=%zu\n",
                      degraded ? "repaired" : "healthy", header.epoch, orphans);
        } else {
          check(!degraded, "repair both directory copies before reclaiming blobs");
          check(orphans && orphans == cfg.confirm_orphans, "orphan count changed");
          for (auto& pair : addresses)
            if (!referenced.count(pair.first)) release(pair.first);
          std::printf("reclaimed=%zu\n", orphans);
        }
      }
      return SPDK_BLOBID_INVALID;
    }
    if (cfg.action == Action::Check)
      check(!orphans && !degraded, "directory needs attention");
    if (cfg.action == Action::Create || cfg.action == Action::Delete)
      check(!degraded, "repair directory before changing pools");
    if (cfg.action == Action::Create) {
      check(selected == entries.size(), "pool name already exists");
      create();
      return SPDK_BLOBID_INVALID;
    }
#endif
    check(selected < entries.size(), "named pool not found");
    auto e = entries[selected];
    check(e.capacity == cfg.capacity && e.stride == cfg.disk_bytes() &&
          cfg.shape_id() == e.layout, "incompatible named pool geometry");
#ifdef CKV_POOL_OFFLINE
    if (cfg.action == Action::Delete) {
      entries.erase(entries.begin() + selected);
      publish();  // Both copies must forget these IDs before ANY reclamation.
      for (auto id : ids) release(id);
      release(e.meta);
      return SPDK_BLOBID_INVALID;
    }
#endif
    // Stable one-based pool extents, independent of SPDK Blob IDs and writer TP.
    // The ordinary qpair path continues to index one address per logical block.
    auto per = cluster / e.stride;
    uint64_t i = 0;
    for (auto id : ids) {
      const auto base = addresses.at(id);
      for (uint64_t j = 0; j < per && i < e.capacity; ++j, ++i)
        map[i] = {id, base + j * e.stride};
    }
    check(i == e.capacity, "incomplete named pool mapping");
    tag = "/" + hex(header.store) + "/" + hex(e.uuid);
    return e.meta;
  }
};
}  // namespace

Id open(const Profile& cfg, spdk_blob_store* bs, const std::vector<SPDKStorageAddress>& found,
        SPDKStorageAddress* map, std::string& tag, const Poll& poll, const Transfer& io) {
  check(spdk_bs_get_cluster_size(bs) == cluster && spdk_bs_get_io_unit_size(bs) == page,
        "unexpected named store geometry");
  Directory d(cfg, bs, poll, io);
  for (auto& a : found) d.remember(a.blob_id, a.logical);
#ifdef CKV_POOL_OFFLINE
  if (cfg.action == Action::Format) {
    d.format();
    return SPDK_BLOBID_INVALID;
  }
#endif
  return d.select(map, tag);
}
}  // namespace ckv::catalog
