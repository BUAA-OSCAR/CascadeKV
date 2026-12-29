// SPDX-License-Identifier: Apache-2.0
#include "directory.h"
#include "directory_format.h"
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
constexpr uint64_t pool_magic = 0x324c4f50564b4343ull;
struct Descriptor {
  uint64_t magic;
  UUID store, uuid;
  uint64_t stride, capacity;
  uint32_t count, checksum;
  char layout[80];
};
static_assert(sizeof(Descriptor) == 144);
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
  auto n = 1 + (capacity - 1) / (cluster / stride);
  check(n <= (bank - page) / sizeof(Id), "pool descriptor too large");
  return n;
}
uint64_t metadata_size(uint64_t capacity) {
  return snapshot_offset + Snapshot::reserved(capacity, stripe);
}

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

struct Directory : Image {
  const Profile& cfg;
  spdk_blob_store* bs;
  const Poll& poll;
  const Transfer& io;
  std::map<Id, uint64_t> addresses;
  std::set<uint64_t> locations;
  std::set<Id> referenced;
  Id root = SPDK_BLOBID_INVALID;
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
  void load() {
    Completion c;
    spdk_bs_get_super(bs, Completion::created, &c);
    c.wait(poll);
    root = c.id;
    claim(root);
    Image alt;
    const auto base = addresses.at(root);
    bool a = read(base, io), b = alt.read(base + bank, io);
    check(a || b, "both directory copies invalid");
    const auto& other = alt.header;
    if (a && b) {
      check(header.store == other.store && header.version == other.version,
            "directory UUID or version mismatch");
      if (header.epoch == other.epoch)
        check(!std::memcmp(&header, &other, sizeof(Header)), "divergent directory copies");
    }
    degraded = !a || !b || header.epoch != other.epoch;
    if (!a || (b && other.epoch > header.epoch)) {
      active = 1;
      static_cast<Image&>(*this) = std::move(alt);
    }
    if (degraded) std::fprintf(stderr, "ckv: degraded directory, using generation %lu\n", header.epoch);
    if (shared()) validate_space();
  }
  // The header is the commit record. Both copies include the extension map.
  void publish() {
    auto payload = encode();
    std::array<unsigned char, page> buf{};
    std::memcpy(buf.data(), &header, sizeof(header));
    for (auto i : {1 - active, active}) {
      auto off = addresses.at(root) + bank * i;
      if (!payload.empty()) io(true, off + page, payload.data(), payload.size());
      io(true, off, buf.data(), page);
      Image copy;
      check(copy.read(off, io) && !std::memcmp(&copy.header, &header, sizeof(header)),
            "directory readback failed");
    }
  }

  Id metadata_blob(uint64_t slot) const {
    return slot ? extensions.at(slot - 1) : root;
  }
  // Ranges are validated before calculating the set of occupied clusters.
  std::vector<bool> occupied() const {
    std::vector<bool> used(extensions.size() + 1);
    used[0] = true;
    for (const auto& e : entries)
      for (auto k = e.meta / cluster; k <= (e.meta + e.bytes - 1) / cluster; ++k)
        used.at(k) = true;
    return used;
  }
  void validate_space() {
    check(extensions.size() < cfg.store_gib, "metadata space exceeds store");
    first_fit(0, (extensions.size() + 1) * cluster);
    auto used = occupied();
    for (size_t i = 1; i < used.size(); ++i) {
      auto id = metadata_blob(i);
      check(used[i] == (id != SPDK_BLOBID_INVALID), "inconsistent metadata extension map");
      if (used[i]) claim(id);
    }
  }
  // Reserve only clusters touched by the new pool. Holes left by a deletion
  // keep later logical offsets stable. Unpublished allocations are orphans.
  void reserve(Entry& e, uint64_t data_count) {
    const auto free = spdk_bs_free_cluster_count(bs);
    check(data_count <= free, "not enough space for pool and metadata");
    if (!shared()) {
      check(metadata_size(e.capacity) <= cluster, "pool index exceeds metadata blob");
      check(data_count < free && size(entries.size() + 1, 0) <= bank - page,
            "not enough space for pool and metadata");
      e.meta = allocate();
      return;
    }
    e.bytes = metadata_size(e.capacity);
    const auto limit = cfg.store_gib * cluster;
    e.meta = first_fit(e.bytes, limit);
    check(e.meta <= limit && e.bytes <= limit - e.meta, "metadata space exhausted");
    const auto last = (e.meta + e.bytes - 1) / cluster;
    if (extensions.size() < last) extensions.resize(last, SPDK_BLOBID_INVALID);
    check(size(entries.size() + 1, extensions.size()) <= bank - page, "directory full");
    const auto first = std::max<uint64_t>(1, e.meta / cluster);
    uint64_t needed = 0;
    for (auto k = first; k <= last; ++k)
      needed += metadata_blob(k) == SPDK_BLOBID_INVALID;
    check(needed <= free - data_count, "not enough space for pool and metadata");
    for (auto k = first; k <= last; ++k) {
      auto& id = extensions[k - 1];
      if (id == SPDK_BLOBID_INVALID) {
        id = allocate();
        claim(id);
      }
    }
  }
  std::vector<Id> detach_unused() {
    std::vector<Id> retired;
    auto used = occupied();
    for (size_t i = 0; i < extensions.size(); ++i) {
      auto& id = extensions[i];
      if (!used[i + 1] && id != SPDK_BLOBID_INVALID) {
        retired.push_back(id);
        id = SPDK_BLOBID_INVALID;
      }
    }
    while (!extensions.empty() && extensions.back() == SPDK_BLOBID_INVALID)
      extensions.pop_back();
    return retired;
  }
  // Descriptors and snapshot headers may straddle nonadjacent physical blobs.
  void transfer(const Entry& e, bool write, uint64_t off, void* data, size_t n) {
    const auto limit = shared() ? e.bytes : cluster;
    check(off <= limit && n <= limit - off, "outside pool metadata");
    if (shared()) off += e.meta;
    while (n) {
      const auto id = shared() ? metadata_blob(off / cluster) : e.meta;
      const auto bytes = std::min<uint64_t>(n, cluster - off % cluster);
      io(write, addresses.at(id) + off % cluster, data, bytes);
      off += bytes;
      data = static_cast<char*>(data) + bytes;
      n -= bytes;
    }
  }
  Index index_for(const Entry& e) const {
    if (!shared()) return {{e.meta}, snapshot_offset};
    const auto begin = e.meta + snapshot_offset;
    Index index;
    index.offset = begin % cluster;
    for (auto k = begin / cluster; k <= (e.meta + e.bytes - 1) / cluster; ++k)
      index.blobs.push_back(metadata_blob(k));
    return index;
  }
  void format() {
    root = allocate();
    header.magic = root_v3;
    header.version = 3;
    header.store = uuid();
    publish();
    Completion c;
    spdk_bs_set_super(bs, root, Completion::done, &c);
    c.wait(poll);
    std::printf("formatted store=%s size=%lu GiB\n", hex(header.store).c_str(), cfg.store_gib);
  }
  void create() {
    auto n = containers(cfg.capacity, cfg.disk_bytes());
    Entry e{uuid(), 0, cfg.disk_bytes(), cfg.capacity, {}, {}, 0};
    check(cfg.shape_id().size() < sizeof(e.layout), "layout name too long");
    reserve(e, n);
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
    transfer(e, true, 0, buf.data(), buf.size());
    std::array<unsigned char, 2 * page> empty{};
    transfer(e, true, snapshot_offset, empty.data(), empty.size());
    entries.push_back(e);
    // Verify before the new entry becomes reachable.
    descriptor(e);
    publish();
  }
  std::vector<Id> descriptor(const Entry& e) {
    auto n = containers(e.capacity, e.stride);
    if (shared()) {
      check(e.bytes == metadata_size(e.capacity), "wrong metadata reservation");
    } else {
      claim(e.meta);
      check(metadata_size(e.capacity) <= cluster, "pool index exceeds metadata blob");
    }
    Bytes buf(page + aligned(n * sizeof(Id)));
    transfer(e, false, 0, buf.data(), buf.size());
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
  Index select(SPDKStorageAddress* map, std::string& tag) {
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
      if (cfg.action == Action::List) {
        std::printf("pool=%s uuid=%s layout=%s capacity=%lu block_bytes=%lu blobs=%zu",
                    e.name, hex(e.uuid).c_str(), e.layout, e.capacity, e.stride, data.size());
        if (shared())
          std::printf(" metadata_offset=%lu metadata_bytes=%lu", e.meta, e.bytes);
        std::putchar('\n');
      }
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
    if (cfg.action == Action::List) {
      if (shared()) {
        size_t count = 1;
        for (auto id : extensions) count += id != SPDK_BLOBID_INVALID;
        std::printf("directory_version=3 metadata_blobs=%zu (including super)\n", count);
      } else {
        std::printf("directory_version=2 dedicated metadata blobs\n");
      }
      return {};
    }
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
      return {};
    }
    if (cfg.action == Action::Check)
      check(!orphans && !degraded, "directory needs attention");
    if (cfg.action == Action::Create || cfg.action == Action::Delete)
      check(!degraded, "repair directory before changing pools");
    if (cfg.action == Action::Create) {
      check(selected == entries.size(), "pool name already exists");
      create();
      return {};
    }
#endif
    check(selected < entries.size(), "named pool not found");
    auto e = entries[selected];
    check(e.capacity == cfg.capacity && e.stride == cfg.disk_bytes() &&
          cfg.shape_id() == e.layout, "incompatible named pool geometry");
#ifdef CKV_POOL_OFFLINE
    if (cfg.action == Action::Delete) {
      entries.erase(entries.begin() + selected);
      auto retired = shared() ? detach_unused() : std::vector<Id>{e.meta};
      publish();  // Both copies must forget these IDs before ANY reclamation.
      for (auto id : ids) release(id);
      for (auto id : retired) release(id);
      return {};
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
    return index_for(e);
  }
};
}  // namespace

Index open(const Profile& cfg, spdk_blob_store* bs,
           const std::vector<SPDKStorageAddress>& found, SPDKStorageAddress* map,
           std::string& tag, const Poll& poll, const Transfer& io) {
  check(spdk_bs_get_cluster_size(bs) == cluster && spdk_bs_get_io_unit_size(bs) == page,
        "unexpected named store geometry");
  Directory d(cfg, bs, poll, io);
  for (auto& a : found) d.remember(a.blob_id, a.logical);
#ifdef CKV_POOL_OFFLINE
  if (cfg.action == Action::Format) {
    d.format();
    return {};
  }
#endif
  return d.select(map, tag);
}
}  // namespace ckv::catalog
