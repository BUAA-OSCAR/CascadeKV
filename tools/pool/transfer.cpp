// SPDX-License-Identifier: Apache-2.0
// Each helper links exactly one backend. A private socket carries the manifest
// and ownership of a bounded shared window. No device addresses cross the wire.
#include "ckv/pool.h"
#include "ckv/shard.h"
#include "transfer.h"
#include "ckv/slots.h"
#include "storage/config.h"
#include "wire.h"

#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace {
using namespace ckv;
using Rows = std::vector<IndexRow>;
void require(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

struct Channel {
  int fd;
  void* data;
  Channel(int socket, int shared) : fd(socket) {
    struct stat st{};
    require(!fstat(shared, &st) && st.st_size == PoolDevice::window,
            "incompatible transfer window");
    data = mmap(nullptr, PoolDevice::window, PROT_READ | PROT_WRITE, MAP_SHARED,
                shared, 0);
    if (data == MAP_FAILED)
      throw std::runtime_error("cannot map transfer buffer");
  }
  ~Channel() { munmap(data, PoolDevice::window); }
  void send(const std::string& s) {
    require(TEMP_FAILURE_RETRY(::send(fd, s.data(), s.size(), MSG_NOSIGNAL)) ==
                ssize_t(s.size()),
            "cannot send to peer");
  }
  std::string get() {
    char buf[4096];
    auto n = TEMP_FAILURE_RETRY(recv(fd, buf, sizeof(buf), MSG_TRUNC));
    require(n > 0 && size_t(n) <= sizeof(buf), "peer failed or invalid packet");
    return {buf, size_t(n)};
  }
  void expect(const char* value) {
    require(get() == value, "unexpected peer message");
  }
};

using Page = std::array<char, Snapshot::page>;
Page marker() {
  Page p{};
  constexpr char tag[] = "CascadeKV offline import v1";
  std::memcpy(p.data(), tag, sizeof(tag));
  return p;
}

// No live snapshot may point into the space we are about to reuse. An
// interrupted import with no published header can be retried from block 1.
void begin_import(PoolDevice& dev) {
  Page first{}, second{}, zero{};
  auto pending = marker();
  if (!pristine(dev)) {
    dev.transfer(false, 0, first.data(), first.size());
    dev.transfer(false, Snapshot::page, second.data(), second.size());
    require(first == pending && second == zero,
            "destination must be a fresh, unused pool");
  }
  dev.transfer(true, 0, pending.data(), pending.size());
}

struct Index {
  bool degraded = false;
  std::string prefix;
  Rows rows;
  Index(const Profile& cfg, PoolDevice& dev) {
    Snapshot snap(dev, cfg.capacity, cfg.storage_identity());
    rows = snap.load(&prefix);
    degraded = snap.degraded_on_load();
    if (!prefix.empty()) {
      auto fields = unpack(prefix);
      require(fields.size() == 2 && fields[0] == "ckv-v1",
              "unsupported model fingerprint format");
    }
    std::unordered_set<uint64_t> refs;
    for (const auto& row : rows) {
      auto id = cfg.physical(row.extent);
      require(id && id <= cfg.capacity && refs.insert(id).second,
              "duplicate or invalid source extent");
      if (cfg.pages())
        require(cfg.valid_writer(cfg.writer_tp(row.extent)),
                "invalid writer TP");
    }
  }
};

uint64_t number(const std::string& v) {
  size_t end = 0;
  auto n = std::stoull(v, &end);
  require(end == v.size() && std::to_string(n) == v,
          "invalid manifest integer");
  return n;
}

// A manifest contains only logical keys and writer geometry. Addresses are
// resolved independently on each side, even for adjacent keys in one file.
void source(Profile& cfg, Channel& ch) {
  auto dev = open_pool_device(cfg, PoolMode::Inspect);
  dev->page_tags = cfg.pages();
  Index idx(cfg, *dev);
  auto bytes = cfg.disk_bytes();
  require(!idx.rows.empty(), "no committed cache blocks to transfer");
  ch.send(pack({"pool-v2", cfg.shape_id(), std::to_string(bytes),
                std::to_string(idx.rows.size())}));
  ch.send(idx.prefix);
  for (const auto& r : idx.rows)
    ch.send(pack({r.key, std::to_string(r.version),
                  std::to_string(cfg.pages() ? cfg.writer_tp(r.extent) : 0)}));
  // The receiver asks for duplicates before issuing any destination writes.
  for (;;) {
    auto request = ch.get();
    if (request == "done") return;
    auto& row = idx.rows.at(number(request));
    for (size_t pos = 0; pos < bytes; pos += PoolDevice::window) {
      auto n = std::min(PoolDevice::window, bytes - pos);
      dev->block(false, cfg.physical(row.extent), pos, ch.data, n);
      ch.send("data");
      ch.expect("next");
    }
  }
}

struct Aligned {
  void* ptr;
  explicit Aligned(size_t size = PoolDevice::window)
      : ptr(std::aligned_alloc(4096, size)) {
    if (!ptr) throw std::bad_alloc();
  }
  ~Aligned() { std::free(ptr); }
  Aligned(const Aligned&) = delete;
};

struct Item {
  IndexRow row{};
  uint64_t writer = 0;
  bool present = false;
};

// Only equal keys written by different TP sizes need a CPU view in the
// source writer's row order. Reuse the same rectangular plan as CUDA.
void repack(const Profile& cfg, unsigned from, unsigned to, const char* in,
            char* out) {
  const uint64_t rows = 2ull * cfg.layers * KVLayout::tokens;
  const auto bytes = cfg.disk_bytes() / to;
  for (unsigned rank = 0; rank < to; ++rank) {
    auto base = page_range(bytes, to, rank, from, 0, bytes).source;
    int rc = plan_shard(
        from, to, rank, rows, bytes / rows, 0, bytes, [&](const ShardCopy& c) {
          for (uint64_t i = 0; i < c.height; ++i)
            std::memcpy(
                out + rank * bytes + (c.row + i) * c.dst_pitch + c.column,
                in + base + c.source + i * c.src_pitch, c.width);
          return 0;
        });
    require(!rc, "cannot compare writer TP layouts");
  }
}

void transfer(const Profile& cfg, PoolDevice& dev, Channel& ch,
              const Item& item, size_t ordinal, Aligned& check) {
  const auto id = cfg.physical(item.row.extent);
  const auto bytes = cfg.disk_bytes();
  const auto writer = cfg.pages() ? cfg.writer_tp(item.row.extent) : 0;
  std::unique_ptr<Aligned> reordered;
  if (writer != item.writer) {
    Aligned original(bytes);
    reordered = std::make_unique<Aligned>(bytes);
    for (size_t pos = 0; pos < bytes; pos += PoolDevice::window)
      dev.block(false, id, pos, static_cast<char*>(original.ptr) + pos,
                std::min(PoolDevice::window, bytes - pos));
    repack(cfg, writer, item.writer, static_cast<char*>(original.ptr),
           static_cast<char*>(reordered->ptr));
  }
  ch.send(std::to_string(ordinal));
  for (size_t pos = 0; pos < bytes; pos += PoolDevice::window) {
    auto n = std::min(PoolDevice::window, bytes - pos);
    ch.expect("data");
    if (!item.present) dev.block(true, id, pos, ch.data, n);
    if (!reordered) dev.block(false, id, pos, check.ptr, n);
    auto* expected =
        reordered ? static_cast<char*>(reordered->ptr) + pos : check.ptr;
    if (std::memcmp(expected, ch.data, n))
      throw std::runtime_error("payload mismatch at block " +
                               std::to_string(ordinal));
    ch.send("next");
  }
}

// Keep index slots and physical extents independent. No background eviction.
class FreeMap {
  std::vector<bool> slots, extents;
  uint32_t slot = 0, extent = 0;
  static uint32_t take(const std::vector<bool>& used, uint32_t& cursor) {
    while (cursor < used.size() && used[cursor]) ++cursor;
    require(cursor < used.size(), "pool allocation exhausted");
    return cursor++;
  }

 public:
  uint64_t version = 0;
  FreeMap(const Profile& cfg, const Rows& live)
      : slots(cfg.capacity), extents(cfg.capacity) {
    for (auto& row : live) {
      slots.at(row.slot) = true;
      extents.at(cfg.physical(row.extent) - 1) = true;
      version = std::max(version, row.version);
    }
  }
  void assign(Item& item, bool renumber) {
    item.row.slot = take(slots, slot);
    item.row.extent =
        KVLayout::pack_extent(item.writer, 1ull + take(extents, extent));
    if (renumber) {
      require(version < UINT64_MAX - 1, "version exhausted");
      item.row.version = ++version;
    }
  }
};

bool interrupted(PoolDevice& dev) {
  Page a{}, b{};
  dev.transfer(false, 0, a.data(), a.size());
  dev.transfer(false, Snapshot::page, b.data(), b.size());
  return a == marker() && b == Page{};
}

void destination(Profile& cfg, Channel& ch, const std::string& op) {
  const bool subset = op == "subset", verify = subset || op == "verify";
  const bool merge = op == "merge" || op == "plan-merge";
  const bool plan = op == "plan" || op == "plan-merge";
  require(plan || verify || merge || op == "copy", "invalid role");
  auto header = unpack(ch.get());
  require(header.size() == 4 && header[0] == "pool-v2" &&
              header[1] == cfg.shape_id() &&
              number(header[2]) == cfg.disk_bytes(),
          "incompatible KV layouts");
  auto count = number(header[3]);
  require(count && count <= cfg.capacity, "insufficient destination capacity");
  auto prefix = ch.get();
  auto model = unpack(prefix);
  require(model.size() == 2 && model[0] == "ckv-v1", "invalid fingerprint");
  std::vector<Item> items(count);
  std::unordered_set<std::string> seen;
  for (auto& item : items) {
    auto fields = unpack(ch.get());
    require(fields.size() == 3 && !fields[0].empty() &&
                seen.insert(fields[0]).second,
            "duplicate or invalid manifest key");
    item.row.key = fields[0];
    item.row.version = number(fields[1]);
    item.writer = number(fields[2]);
    require(
        item.row.version && item.row.version != UINT64_MAX &&
            (cfg.pages() ? cfg.valid_writer(item.writer) : item.writer == 0),
        "incompatible version or writer TP");
  }
  auto dev = open_pool_device(
      cfg, (verify || plan) ? PoolMode::Inspect : PoolMode::Import);
  dev->page_tags = cfg.pages();
  bool fresh = pristine(*dev) || interrupted(*dev);
  require(fresh || merge || verify, "destination must be a fresh, unused pool");
  require(!verify || !fresh, "unpublished destination");
  Snapshot snap(*dev, cfg.capacity, prefix + cfg.storage_identity());
  Rows rows;
  std::unordered_map<std::string, IndexRow> existing;
  bool repair = false;
  if (!fresh) {
    Index idx(cfg, *dev);
    require(idx.prefix == prefix, "model fingerprint differs");
    repair = merge && idx.degraded;
    rows = std::move(idx.rows);
    for (auto& r : rows) existing.emplace(r.key, r);
  }
  FreeMap free(cfg, rows);
  size_t missing = 0;
  for (auto& item : items) {
    auto it = existing.find(item.row.key);
    if (it == existing.end()) {
      require(!verify, "missing destination key");
      ++missing;
      continue;
    }
    auto& old = it->second;
    if (verify && !subset)
      require(item.row.version == old.version &&
                  (!cfg.pages() || cfg.writer_tp(old.extent) == item.writer),
              "version or writer TP differs");
    item.present = true;
    item.row = old;
  }
  if (verify && !subset)
    require(rows.size() == count, "committed count differs");
  if (missing)
    require(rows.size() + missing <= Slots::target(cfg.capacity),
            "insufficient destination capacity including eviction reserve");
  for (auto& item : items)
    if (!item.present) free.assign(item, !fresh);
  std::printf("existing=%zu duplicate_keys=%zu missing=%zu capacity=%u\n",
              rows.size(), items.size() - missing, missing, cfg.capacity);
  Aligned check;
  // Compare every existing key first, including dry-run merges.
  for (size_t i = 0; i < items.size(); ++i)
    if (items[i].present) transfer(cfg, *dev, ch, items[i], i, check);
  // The first commit can make every key visible before the second
  // header/bank is durable. A no-op merge must finish that repair too.
  if (!plan && (missing || repair)) {
    if (fresh) {
      begin_import(*dev);
    } else {
      // Normal recovery mirrors the latest committed mapping before older
      // references are reused. Never put the fresh-import marker on a live pool.
      auto synced = snap.load();
      require(synced.size() == rows.size(),
              "destination changed during recovery");
    }
    for (size_t i = 0; i < items.size(); ++i) {
      if (items[i].present) continue;
      transfer(cfg, *dev, ch, items[i], i, check);
      rows.push_back(items[i].row);
    }
    if (missing) {
      snap.save(rows);
      snap.save(rows);
    }
    dev->strict_check = true;
    Index published(cfg, *dev);
    require(published.prefix == prefix && published.rows.size() == rows.size(),
            "cannot reload destination snapshot");
    std::unordered_map<std::string, IndexRow> committed;
    for (auto& row : published.rows) committed.emplace(row.key, row);
    for (auto& r : rows) {
      const auto& got = committed.at(r.key);
      require(got.version == r.version && got.extent == r.extent &&
                  got.slot == r.slot,
              "incorrect published mapping");
    }
  }
  ch.send("done");
  std::printf("%s %lu blocks (%lu bytes)\n",
              plan     ? "planned"
              : verify ? "matched"
                       : "processed",
              count, count * cfg.disk_bytes());
}

}  // namespace

void pool_operation(ckv::Profile& cfg, const std::string& op, int socket,
                    int shared) {
  Channel ch(socket, shared);
  if (op == "send" || op == "describe")
    source(cfg, ch);
  else
    destination(cfg, ch, op);
}
void inspect_pool(ckv::Profile& cfg, bool strict) {
  auto dev = open_pool_device(cfg, PoolMode::Inspect);
  dev->strict_check = strict;
  if (pristine(*dev)) {
    std::printf("fresh pool capacity=%u committed=0\n", cfg.capacity);
  } else {
    dev->page_tags = cfg.pages();
    Index idx(cfg, *dev);
    std::printf(
        "layout=%s block_bytes=%lu capacity=%u committed=%zu valid_bytes=%lu\n",
        cfg.shape_id().c_str(), cfg.disk_bytes(), cfg.capacity, idx.rows.size(),
        cfg.disk_bytes() * idx.rows.size());
  }
}
