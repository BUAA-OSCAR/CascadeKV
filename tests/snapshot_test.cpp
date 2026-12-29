// SPDX-License-Identifier: Apache-2.0
#include "model_fixture.h"
#include "ckv/snapshot.h"
#include "snapshot_format.h"
#include "blob.h"
#include "claims.h"

#include <cstring>
#include <stdexcept>
#include <fstream>
#include <filesystem>
#include <unistd.h>

using namespace ckv;
namespace {
void check(bool ok) {
  if (!ok) throw std::runtime_error("snapshot check failed");
}
template <class Fn>
void reject(Fn fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("unexpected snapshot success");
}
constexpr uint32_t capacity = 1024;
struct Disk : SnapshotDevice {
  uint64_t persistent_id(uint64_t ref) const override {
    return (1ull << 32) + ref;
  }
  uint64_t runtime_id(uint64_t id) const override {
    check(id > (1ull << 32));
    return id - (1ull << 32);
  }
  std::vector<char> data =
      std::vector<char>(Snapshot::reserved(capacity, stripe));
  int fail = -1;
  void transfer(bool write, uint64_t offset, void* p, size_t n) override {
    check(offset % 4096 == 0 && n % 4096 == 0 && offset + n <= data.size());
    if (!write) {
      std::memcpy(p, data.data() + offset, n);
      return;
    }
    if (fail == 0) {
      // Simulate a torn record or a partially persisted commit page.
      std::memcpy(data.data() + offset, p, 13);
      fail = -1;
      throw std::runtime_error("simulated power loss");
    }
    --fail;
    std::memcpy(data.data() + offset, p, n);
  }
};
void calibrated_claims() {
  auto id = std::to_string(getpid());
  Profile p{};
  p.block_bytes = 48ull << 20;
  p.ranks = 1;
  p.capacity = 20;
  p.read_qd = 16;
  p.shm_id = 0x80000000u + getpid();  // Outside the profile's valid ID range.
  p.devices = {"test-" + id};
  const auto pool = "shared-" + id;
  auto before = p;
  {
    Claims primary;
    primary.acquire(p, pool, true);
    reject([&] { Claims{}.acquire(p, pool, false); });
    p.sizing = {6.865, 24.765, 2.159, 128, 1, 128, 8192};
    check(before.chunk_bytes() != p.chunk_bytes());
    primary.publish(p, pool);
    Claims worker;
    worker.acquire(p, pool, false);
    reject([&] { Claims{}.acquire(before, pool, false); });
    reject([&] { Claims{}.acquire(p, pool + "-other", false); });
    reject([&] { Claims{}.acquire(p, pool, true); });
  }
  reject([&] { Claims{}.acquire(p, pool, false); });
  unlink(("/dev/shm/ckv-group-" + std::to_string(p.shm_id)).c_str());
  unlink(("/dev/shm/ckv-disk-test-" + id).c_str());
}
void config() {
  TestModel model;
  auto path = std::filesystem::temp_directory_path() /
              ("ckv-profile-" + std::to_string(getpid()) + ".json");
  auto profile = [&](const char* extra) {
    std::ofstream(path)
        << R"({"devices":["ffff:ff:1f.7"],"cores":[1],"ranks":1,"capacity":8,"shm_id":2,"model_config":)"
        << model.gqa(1, 1, 4)
        << R"(,"offset_mib":4,"allow_raw_nvme":true,"read_priority":true,)"
        << extra << "}";
    return Profile::load(path.c_str());
  };
  auto p = profile(R"("snapshot_core":0)");
  check(p.snapshot_interval_ms == 5000);
  check(!p.named_store());
  auto automatic = profile(R"("snapshot_core":0,"pool_name":"qa")");
  auto fixed = profile(R"("snapshot_core":0,"pool_name":"qa","store_gib":12)");
  const auto session = automatic.identity();
  check(automatic.named_store() && automatic.auto_store && !automatic.store_gib);
  size_named_store(automatic, automatic.offset_bytes + (12ull << 30) + stripe - 1);
  check(automatic.store_gib == 12 && automatic.identity() == session);
  check(automatic.storage_identity() == fixed.storage_identity());
  check(automatic.identity() != fixed.identity());
  reject([&] { profile(R"("snapshot_core":0,"pool_name":"qa","store_gib":0)"); });
  reject([&] { size_named_store(automatic, automatic.offset_bytes); });
  reject([&] { size_named_store(automatic, automatic.offset_bytes + (4ull << 30) - 1); });
  automatic.devices.resize(3);
  size_named_store(automatic, automatic.offset_bytes + (3ull << 30) + 2731 * stripe - 1);
  check(automatic.store_gib == 9);
  size_named_store(automatic, automatic.offset_bytes + (3ull << 30) + 2731 * stripe);
  check(automatic.store_gib == 10);
  size_named_store(automatic, UINT64_MAX);
  check(automatic.store_gib == 65536);
  auto runtime = p;
  runtime.shm_id++;
  runtime.priority = false;
  check(p.identity() != runtime.identity());
  check(p.storage_identity() == runtime.storage_identity());
  runtime.capacity++;
  check(p.storage_identity() != runtime.storage_identity());
  check(p.identity() ==
        profile(R"("snapshot_core":2,"snapshot_interval_ms":50)").identity());
  reject([&] { profile(R"("snapshot_core":1)"); });
  reject([&] { profile(R"("snapshot_core":2,"index_path":"/tmp/map")"); });
  reject([&] { profile(R"("snapshot_core":2,"snapshot_interval_ms":0)"); });
  reject([&] { profile(R"("snapshot_core":null)"); });
  reject([&] { profile(R"("snapshot_interval_ms":5000)"); });
  reject([&] { profile(R"("snapshot_core":2,"index_path":null)"); });
  unlink(path.c_str());
}
}  // namespace
int main() {
  calibrated_claims();
  config();
  const std::string key("a\0z", 3);
  Disk disk;
  auto probe = [&](Disk& target) {
    return spdk_snapshot::probe_ids(capacity, 32,
                                    [&](auto off, auto* dst, auto n) {
                                      target.transfer(false, off, dst, n);
                                    });
  };
  // CKV2: two blocks share a real Blob ID. The descriptor may even list
  // blobs in descending ID order. Neither affects the committed IDs.
  {
    Profile p{};
    p.store_gib = 12;
    p.capacity = 3;
    SPDKStorageAddress entries[] = {{99, 4096}, {99, 8192}, {42, 12288}};
    struct NamedDisk : Disk {
      SPDKStorageMap map;
      NamedDisk(const Profile& p, const SPDKStorageAddress* addr)
          : map(p, addr) {
        page_tags = true;
      }
      uint64_t persistent_id(uint64_t ref) const override {
        return map.persistent_id(ref);
      }
      uint64_t runtime_id(uint64_t id) const override {
        return map.runtime_id(id);
      }
    } named(p, entries);
    Snapshot snapshot(named, capacity, "named");
    const auto a = KVLayout::pack_extent(2, 2);
    const auto b = KVLayout::pack_extent(8, 1);
    snapshot.save({{5, 1, "a", a}, {9, 2, "b", b}});
    check(probe(named) == std::vector<uint64_t>({2, 1}));
    auto restored = Snapshot(named, capacity, "named").load();
    check(restored.size() == 2 && restored[0].extent == a &&
          restored[1].extent == b);
    reject([&] { snapshot.save({{0, 1, "reserved", a | (1ull << 55)}}); });
    reject([&] { named.runtime_id(0); });
    reject([&] { named.runtime_id(99); });
    reject([&] { named.persistent_id(4); });
  }
  check(probe(disk).empty());
  Snapshot db(disk, capacity, "model");
  check(db.load().empty());
  check(probe(disk).empty());
  db.save({{3, 7, key, 17}});
  auto original = disk.data;
  check(probe(disk) == std::vector<uint64_t>({(1ull << 32) + 17}));
  check(original == disk.data);
  reject([&] { Snapshot(disk, capacity, "other").load(); });
  check(original == disk.data);
  std::vector<IndexRow> next;
  for (uint32_t i = capacity; i > 0; --i)
    next.push_back(
        {i - 1, i + 7, std::to_string(i) + std::string(114, 'z'), i});
  for (int step = 0; step < 3; ++step) {
    Disk broken = disk;
    Snapshot writer(broken, capacity, "model");
    auto restored = writer.load().at(0);
    check(restored.key == key && restored.extent == 17);
    broken.fail = step;
    reject([&] { writer.save(next); });
    auto image = broken.data;
    reject([&] { writer.save({}); });
    check(image == broken.data);
    auto rows = writer.load();
    if (step < 2)
      check(rows.size() == 1 && rows[0].key == key && rows[0].slot == 3);
    else
      check(rows.size() == capacity && rows.front().version == 8 &&
            rows.back().key == next.front().key);
    check(!std::memcmp(broken.data.data(), broken.data.data() + Snapshot::page,
                       Snapshot::page));
    writer.save({});
    check(Snapshot(broken, capacity, "model").load().empty());
  }
  db.save(next);
  check(probe(disk).size() == 32);
  disk.data[2 * Snapshot::page + Snapshot::bank_size(capacity)] ^= 1;
  reject([&] { Snapshot(disk, capacity, "model").load(); });
  reject([&] { probe(disk); });
  disk.data[0] ^= 1;
  disk.data[Snapshot::page] ^= 1;
  reject([&] { probe(disk); });
  reject([&] { Snapshot(disk, capacity, "model").load(); });
}
