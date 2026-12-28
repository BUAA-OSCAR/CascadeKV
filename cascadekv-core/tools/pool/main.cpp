// SPDX-License-Identifier: Apache-2.0
// Each helper links exactly one backend. A private socket carries the manifest
// and ownership of a bounded shared window. No device addresses cross the wire.
#include "ckv/pool.h"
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
    if (data == MAP_FAILED) throw std::runtime_error("cannot map transfer buffer");
  }
  ~Channel() { munmap(data, PoolDevice::window); }
  void send(const std::string& s) {
    require(TEMP_FAILURE_RETRY(::send(fd, s.data(), s.size(), MSG_NOSIGNAL)) ==
                ssize_t(s.size()), "cannot send to peer");
  }
  std::string get() {
    char buf[4096];
    auto n = TEMP_FAILURE_RETRY(recv(fd, buf, sizeof(buf), MSG_TRUNC));
    require(n > 0 && size_t(n) <= sizeof(buf), "peer failed or invalid packet");
    return {buf, size_t(n)};
  }
  void expect(const char* value) { require(get() == value, "unexpected peer message"); }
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
  std::string prefix;
  Rows rows;
  Index(const Profile& cfg, PoolDevice& dev) {
    Snapshot snap(dev, cfg.capacity, cfg.storage_identity());
    rows = snap.load(&prefix);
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
      if (cfg.pages()) require(cfg.valid_writer(row.extent >> 32), "invalid writer TP");
    }
  }
};

uint64_t number(const std::string& v) {
  size_t end = 0;
  auto n = std::stoull(v, &end);
  require(end == v.size() && std::to_string(n) == v, "invalid manifest integer");
  return n;
}

void source(Profile& cfg, Channel* ch, bool plan) {
  auto dev = open_pool_device(cfg, PoolMode::Inspect);
  dev->page_tags = cfg.pages();
  Index idx(cfg, *dev);
  auto bytes = cfg.disk_bytes();
  std::printf("layout=%s block_bytes=%lu capacity=%u committed=%zu valid_bytes=%lu\n",
              cfg.shape_id().c_str(), bytes, cfg.capacity, idx.rows.size(),
              bytes * idx.rows.size());
  std::fflush(stdout);
  if (!ch) return;
  require(!idx.rows.empty(), "no committed cache blocks to transfer");
  ch->send(pack({"pool-v1", cfg.shape_id(), std::to_string(bytes),
                 std::to_string(idx.rows.size())}));
  ch->send(idx.prefix);
  ch->expect("ready");
  if (plan) return;
  for (const auto& r : idx.rows) {
    ch->send(pack({r.key, std::to_string(r.version),
                   std::to_string(cfg.pages() ? r.extent >> 32 : 0)}));
    for (size_t pos = 0; pos < bytes; pos += PoolDevice::window) {
      auto n = std::min(PoolDevice::window, bytes - pos);
      dev->block(false, cfg.physical(r.extent), pos, ch->data, n);
      ch->send("data");
      ch->expect("next");
    }
  }
  ch->send("end");
  ch->expect("done");
}

struct Aligned {
  void* ptr = std::aligned_alloc(4096, PoolDevice::window);
  Aligned() { if (!ptr) throw std::bad_alloc(); }
  ~Aligned() { std::free(ptr); }
};

void destination(Profile& cfg, Channel& ch, bool verify, bool plan) {
  auto header = unpack(ch.get());
  require(header.size() == 4 && header[0] == "pool-v1" &&
          header[1] == cfg.shape_id() && number(header[2]) == cfg.disk_bytes(),
          "incompatible KV layouts");
  auto count = number(header[3]);
  require(count && count <= cfg.capacity, "insufficient destination capacity");
  if (!verify)
    require(count <= Slots::target(cfg.capacity),
            "increase capacity to leave room for eviction headroom");
  auto prefix = ch.get();
  auto model = unpack(prefix);
  require(model.size() == 2 && model[0] == "ckv-v1", "invalid fingerprint");
  if (plan) {
    std::printf("layout and capacity OK, target capacity=%u (not opened)\n",
                cfg.capacity);
    ch.send("ready");
    return;
  }
  auto dev = open_pool_device(cfg, verify ? PoolMode::Inspect : PoolMode::Import);
  dev->page_tags = cfg.pages();
  // Validate the complete destination identity before writing any payload.
  Snapshot snap(*dev, cfg.capacity, prefix + cfg.storage_identity());
  std::unordered_map<std::string, IndexRow> existing;
  if (verify) {
    Index idx(cfg, *dev);
    require(idx.prefix == prefix && idx.rows.size() == count,
            "fingerprint or committed count differs");
    for (auto& row : idx.rows) existing.emplace(row.key, row);
  } else {
    begin_import(*dev);
  }
  Rows rows;
  if (!verify) rows.reserve(count);
  uint64_t next_report = 1ull << 30;
  Aligned check;
  ch.send("ready");
  for (uint32_t i = 0; i < count; ++i) {
    auto fields = unpack(ch.get());
    require(fields.size() == 3, "invalid row");
    auto version = number(fields[1]), writer = number(fields[2]);
    require(version && version != UINT64_MAX &&
            (cfg.pages() ? cfg.valid_writer(writer) : writer == 0),
            "incompatible version or writer TP");
    uint64_t id = uint64_t(i) + 1;
    if (verify) {
      auto it = existing.find(fields[0]);
      require(it != existing.end() && it->second.version == version &&
              (!cfg.pages() || it->second.extent >> 32 == writer),
              "key, version or writer TP differs");
      id = cfg.physical(it->second.extent);
      existing.erase(it);
    }
    for (size_t pos = 0; pos < cfg.disk_bytes(); pos += PoolDevice::window) {
      size_t n = std::min(PoolDevice::window, cfg.disk_bytes() - pos);
      ch.expect("data");
      if (!verify) dev->block(true, id, pos, ch.data, n);
      dev->block(false, id, pos, check.ptr, n);
      if (std::memcmp(check.ptr, ch.data, n))
        throw std::runtime_error("payload mismatch at block " + std::to_string(i));
      ch.send("next");
    }
    if (!verify) rows.push_back({i, version, fields[0], (writer << 32) | id});
    const auto bytes = (uint64_t(i) + 1) * cfg.disk_bytes();
    if (bytes >= next_report) {
      std::fprintf(stderr, "ckv-pool: %u/%lu blocks verified (%lu MiB)\n",
                   i + 1, count, bytes >> 20);
      next_report += 1ull << 30;
    }
  }
  ch.expect("end");
  if (!verify) {
    snap.save(rows);
    snap.save(rows);  // Populate both file banks and replace the import marker.
    Index published(cfg, *dev);
    require(published.prefix == prefix && published.rows.size() == count,
            "cannot reload destination snapshot");
    for (auto& row : published.rows) {
      const auto& expected = rows.at(row.slot);
      require(row.version == expected.version && row.key == expected.key &&
              row.extent == expected.extent, "incorrect published mapping");
    }
  }
  ch.send("done");
  std::printf("%s %lu blocks, %lu bytes verified\n",
              verify ? "matched" : "imported", count, count * cfg.disk_bytes());
}
}  // namespace

int main(int argc, char** argv) try {
  require(argc == 3 || argc == 5, "use the ckv-pool frontend");
  std::string op(argv[1]);
  Json json(json_object_from_file(argv[2]), json_object_put);
  require(json && json_object_is_type(json.get(), json_type_object), "bad profile");
  auto cfg = Profile::from_config({json.get()}, nullptr);
  if (argc == 3 && op == "info") {
    source(cfg, nullptr, false);
  } else if (argc == 3 && op == CKV_CREATE_COMMAND) {
    auto dev = open_pool_device(cfg, PoolMode::Create);
    require(pristine(*dev), "pool initialization failed");
    std::printf("created %s capacity=%u\n", cfg.shape_id().c_str(), cfg.capacity);
  } else {
    require(argc == 5, "invalid command or missing explicit create flag");
    Channel ch(std::stoi(argv[3]), std::stoi(argv[4]));
    if (op == "send" || op == "describe") source(cfg, &ch, op == "describe");
    else {
      require(op == "copy" || op == "verify" || op == "plan", "invalid role");
      destination(cfg, ch, op == "verify", op == "plan");
    }
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "ckv-pool: %s\n", e.what());
  return 1;
}
