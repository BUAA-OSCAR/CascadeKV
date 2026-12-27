// SPDX-License-Identifier: Apache-2.0
// Standalone test only creates files under a new temporary directory.
#include "file_blob.h"
#include "ckv/snapshot.h"
#include "stats.h"
#include "ckv/io.h"
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <cstring>
#include <map>
#include <chrono>
#include <stdexcept>
#include <unistd.h>

#define REQUIRE(x)                          \
  do {                                      \
    if (!(x)) throw std::runtime_error(#x); \
  } while (0)
using namespace ckv;
namespace fs = std::filesystem;
constexpr uint64_t MiB = 1ull << 20;
struct Scratch {
  fs::path path;
  Scratch() {
    auto p = (fs::temp_directory_path() / "ckv-uring-XXXXXX").string();
    REQUIRE(mkdtemp(p.data()));
    path = p;
  }
  ~Scratch() {
    std::error_code err;
    fs::remove_all(path, err);
  }
};
void run(uint64_t block, uint64_t expected_piece, uint64_t last,
         double control_us = 0, bool priority = true) {
  const auto capacity = last + 1;
  Scratch tmp;
  const auto config = tmp.path / "io.json";
  auto path = tmp.path / "store";
  std::ofstream file_config(config);
  file_config << R"({"backend":"io_uring","storage_path":)" << path
              << R"(,"block_bytes":)" << block << R"(,"capacity":)" << capacity
              << R"(,"read_qd":32,"ranks":1,
         "read_priority":)"
              << std::boolalpha << priority
              << R"(,"cores":[0],"snapshot_core":1)";
  if (control_us)
    file_config << R"(,"chunk_sizing":{"method":"paper","ssd_gib_s":8,)"
                << R"("h2d_gib_s":16,"dseq_kib":128,"ssd_count":2,)"
                << R"("stripe_kib":128,"control_us":)" << control_us << "}";
  file_config << "}";
  file_config.close();
  auto cfg = Profile::load(config.c_str());
  auto name = "test-" + std::to_string(getpid());
  auto piece = cfg.chunk_bytes(), stride = cfg.block_bytes;
  REQUIRE(piece == expected_piece && stride == block);
  REQUIRE(file::blocks_per_blob(stride) == last);
  auto distance = [&](uint64_t n) {
    auto size = n * block;
    return std::max(size, file::target_blob_size) -
           std::min(size, file::target_blob_size);
  };
  REQUIRE(distance(last) <= distance(last - 1));
  REQUIRE(distance(last) <= distance(last + 1));
  REQUIRE(file::locate(last, stride).offset == (last - 1) * stride);
  REQUIRE(file::locate(capacity, stride).file == 1 &&
          !file::locate(capacity, stride).offset);
  auto device = open_snapshot_device(cfg, name);
  const auto identity = cfg.storage_identity();
  Snapshot state(*device, capacity, 1, identity);
  REQUIRE(state.load().empty());
  ckv_io_t* c = nullptr;
  REQUIRE(!ckv_open(config.c_str(), 0, 1, name.c_str(), &c));
  std::unique_ptr<ckv_io_t, decltype(&ckv_close)> owner(c, ckv_close);
  ckv_layout layout{};
  REQUIRE(!ckv_get_layout(c, &layout));
  REQUIRE(layout.block_bytes == stride && layout.read_qd == 32);
  void* buf;
  uint64_t ref, id;
  REQUIRE(!ckv_alloc(c, 2 * stride, &buf, &ref));
  auto* b = static_cast<unsigned char*>(buf);
  auto* shared = static_cast<unsigned char*>(layout.write_base);
  for (size_t i = 0; i < block; ++i) {
    b[i] = i / piece + 1;
    shared[i] = 200 - i / piece;
  }
  std::map<uint64_t, uint64_t> expected;
  auto drain = [&] {
    auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!expected.empty()) {
      REQUIRE(std::chrono::steady_clock::now() < end);
      ckv_result out[3];
      int n = ckv_poll(c, out, 3);
      REQUIRE(n >= 0 && n <= 3);
      for (int i = 0; i < n; ++i) {
        REQUIRE(!out[i].status &&
                out[i].completed_bytes == expected.at(out[i].request_id));
        REQUIRE(expected.erase(out[i].request_id) == 1);
      }
    }
  };
  REQUIRE(ckv_read(c, 0, ref, 0, 0, piece, &id) == -EINVAL);
  REQUIRE(ckv_read(c, 1, ref, 1, 0, piece, &id) == -EINVAL);
  REQUIRE(ckv_read(c, capacity + 1, ref, 0, 0, piece, &id) == -EINVAL);
  auto first = path / "data/blob_000000.dat";
  auto second = path / "data/blob_000001.dat";
  REQUIRE(fs::file_size(first) == last * block);
  REQUIRE(fs::file_size(second) == block);
  // Keep the adjacent slot intact while writing a non-full final piece.
  b[block] = 0xa5;
  shared[block] = 0xa5;
  REQUIRE(!ckv_write(c, last, ref, 0, 0, block, &id));
  expected[id] = block;
  REQUIRE(!ckv_write(c, capacity, CKV_WRITE_REGION, 0, 0, block, &id));
  expected[id] = block;
  REQUIRE(ckv_free(c, ref) == -EBUSY);
  drain();
  REQUIRE(b[block] == 0xa5 && shared[block] == 0xa5);
  REQUIRE(fs::file_size(first) == last * block);
  REQUIRE(fs::file_size(second) == block);
  std::memset(b, 0xff, 2 * stride);
  for (unsigned j = 0; j < 2; j++)
    for (uint64_t pos = 0; pos < block; pos += piece) {
      auto len = std::min(piece, block - pos);
      REQUIRE(!ckv_read(c, last + j, ref, j * stride + pos, pos, len, &id));
      expected[id] = len;
    }
  drain();
  REQUIRE(ckv_read_bytes(c) == 2 * block);
  for (size_t i = 0; i < stride; ++i) {
    REQUIRE(b[i] == i / piece + 1);
    REQUIRE(b[i + stride] == 200 - i / piece);
  }
  auto stats = ckv_uring_counters(c);
  const auto count = 2 * ((block + piece - 1) / piece);
  REQUIRE(stats.reads == count && stats.writes == count &&
          stats.completed == 2 * count);
  REQUIRE(stats.peak == std::min<uint64_t>(32, count) && !stats.outstanding);
  std::printf("SQEs read=%lu write=%lu peak=%u\n", stats.reads, stats.writes,
              stats.peak);
  // FIFO serves the first write. Read priority defers it until the read drains.
  REQUIRE(!ckv_write(c, 1, ref, 0, 0, block, &id));
  expected[id] = block;
  REQUIRE(!ckv_read(c, capacity, ref, stride, 0, block, &id));
  expected[id] = block;
  ckv_result result{};
  REQUIRE(ckv_poll(c, &result, 1) == 0);
  REQUIRE(ckv_uring_counters(c).writes ==
          count + (priority ? 0 : std::min<uint64_t>(32, count / 2)));
  drain();
  if (priority) {
    // An aged write gets one credit even when reads could fill the ring.
    auto writes = ckv_uring_counters(c).writes;
    REQUIRE(!ckv_write(c, 1, ref, 0, 0, block, &id));
    expected[id] = block;
    REQUIRE(!ckv_read(c, capacity, ref, stride, 0, block, &id));
    expected[id] = block;
    REQUIRE(ckv_poll(c, &result, 1, WritePressure::Aged) == 0);
    REQUIRE(ckv_uring_counters(c).writes == writes + 1);
    drain();
  }
  // EOF on the payload boundary is valid. A missing 4 KiB must fail.
  REQUIRE(!ckv_read(c, capacity, ref, 0, 0, block, &id));
  expected[id] = block;
  drain();
  fs::resize_file(second, block - 4096);
  REQUIRE(!ckv_read(c, capacity, ref, 0, 0, block, &id));
  int rc = 0;
  do {
    rc = ckv_poll(c, &result, 1);
  } while (!rc);
  REQUIRE(rc == 1 && result.request_id == id && result.status == -EIO &&
          !result.completed_bytes);
  REQUIRE(!ckv_uring_counters(c).outstanding);
  fs::resize_file(second, block);
  REQUIRE(!ckv_free(c, ref));
  owner.reset();
  std::vector<uint32_t> retiring{3, 4};
  REQUIRE(device->retire(retiring) && retiring.empty());
  REQUIRE(!device->retire(retiring) &&
          retiring == std::vector<uint32_t>({3, 4}));
  state.save({{0, 1, "key-a", {last}}});      // A, generation 2
  state.save({{1, 2, "key-b", {capacity}}});  // B, generation 3
  device.reset();
  REQUIRE(identity.find("uring-v3/") == 0);
  device = open_snapshot_device(cfg, name);
  bool wrong_layout = false;
  try {
    auto legacy = "uring-v1/" + identity.substr(9);
    Snapshot(*device, capacity, 1, legacy).load();
  } catch (const std::runtime_error&) {
    wrong_layout = true;
  }
  REQUIRE(wrong_layout);
  device.reset();
  auto meta = path / "metadata";
  fs::resize_file(meta / "snapshot_B.dat", 4097);
  device = open_snapshot_device(cfg, name);
  Snapshot recovered(*device, capacity, 1, identity);
  auto rows = recovered.load();
  REQUIRE(rows.size() == 1 && rows[0].key == "key-a" &&
          rows[0].extents.at(0) == last);
  device.reset();
  for (auto filename : {"snapshot_A.dat", "snapshot_B.dat"})
    fs::resize_file(meta / filename, 0);
  device = open_snapshot_device(cfg, name);
  bool rejected = false;
  try {
    Snapshot(*device, capacity, 1, identity).load();
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  REQUIRE(rejected);
  std::printf(
      "PASS block=%lu chunk=%lu stride=%lu cross-file, exact tail, CQE, "
      "snapshot "
      "recovery\n",
      block, piece, stride);
}
// Use the v2 byte layout and a model fingerprint containing a NUL.
void migrate() {
  Scratch tmp;
  auto dir = tmp.path / "files";
  auto config = tmp.path / "io.json";
  std::ofstream(config)
      << R"({"backend":"io_uring","storage_path":)" << dir
      << R"(,"block_bytes":50331648,"ranks":1,"capacity":2,"cores":[0],"snapshot_core":1,"read_priority":true})";
  auto initial = Profile::load(config.c_str());
  auto device = open_snapshot_device(initial, "first");
  const std::string model("m\0odel", 6);
  std::string legacy = model + "uring-v2/1/2/50331648/1048576/" + dir.string();
  Snapshot old(*device, 2, 1, legacy);
  REQUIRE(old.load().empty());
  old.save({{0, 7, "prefix", {1}}});
  device.reset();
  // v2 recorded the previous rounding decision with the measurements.
  std::ofstream(dir / "calibration.json")
      << R"({"block_bytes":50331648,"ranks":1,"chunk_bytes":1048576,"chunk_sizing":{"ssd_count":1,"stripe_kib":128,"dseq_kib":128,"dseq_max_kib":4096,"control_us":1,"h2d_gib_s":24,"ssd_gib_s":8}})";
  auto current = Profile::load(config.c_str());
  REQUIRE(initial.chunk_bytes() == MiB && current.chunk_bytes() == 2 * MiB);
  REQUIRE(initial.storage_identity() == current.storage_identity());
  REQUIRE(initial.identity() != current.identity());
  for (int i = 0; i < 2; ++i) {
    device = open_snapshot_device(current, "next");
    bool rejected = false;
    try {
      Snapshot(*device, 2, 1, "wrong" + current.storage_identity()).load();
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    REQUIRE(rejected);
    auto rows =
        Snapshot(*device, 2, 1, model + current.storage_identity()).load();
    REQUIRE(rows.size() == 1 && rows[0].key == "prefix" &&
            rows[0].version == 7 && rows[0].extents[0] == 1);
    device.reset();
  }
}
int main() try {
  migrate();
  run(48 * MiB, MiB, 21);
  run(47 * MiB, 2 * MiB, 22, 4);
  run(7776 * 1024, MiB, 135, 0, false);
  run(7776 * 1024, MiB / 2, 135, 2);
  run(48 * MiB, MiB / 2, 21, .25);
} catch (const std::exception& e) {
  std::fprintf(stderr, "uring test: %s\n", e.what());
  return 1;
}
