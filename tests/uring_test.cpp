// SPDX-License-Identifier: Apache-2.0
// Standalone test only creates files under a new temporary directory.
#include "../cascadekv-core/uring/file_blob.h"
#include "../cascadekv-core/snapshot.h"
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
void run(uint64_t block) {
  Scratch tmp;
  const auto config = tmp.path / "io.json";
  auto path = tmp.path / "store";
  std::ofstream(config) << R"({"backend":"io_uring","storage_path":)" << path
                        << R"(,"block_bytes":)" << block
                        << R"(,"capacity":22,"read_qd":32,"ranks":1,
         "read_priority":true,"cores":[0],"snapshot_core":1})";
  auto cfg = Profile::load(config.c_str());
  auto name = "test-" + std::to_string(getpid());
  auto piece = cfg.chunk_bytes(), stride = cfg.slot_bytes();
  REQUIRE(piece == 2 * MiB && stride == 48 * MiB);
  REQUIRE(file::locate(21, stride).offset == 20 * stride);
  REQUIRE(file::locate(22, stride).file == 1 &&
          !file::locate(22, stride).offset);
  auto device = open_snapshot_device(cfg, name);
  const auto identity = cfg.storage_identity();
  Snapshot state(*device, 22, 1, identity);
  REQUIRE(state.load().empty());
  ckv_io_t* c = nullptr;
  REQUIRE(!ckv_open(config.c_str(), 0, 1, name.c_str(), &c));
  std::unique_ptr<ckv_io_t, decltype(&ckv_close)> owner(c, ckv_close);
  ckv_layout layout{};
  REQUIRE(!ckv_get_layout(c, &layout));
  REQUIRE(layout.slot_bytes == stride && layout.read_qd == 32);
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
  REQUIRE(ckv_read(c, 23, ref, 0, 0, piece, &id) == -EINVAL);
  REQUIRE(!ckv_write(c, 21, ref, 0, 0, block, &id));
  expected[id] = block;
  REQUIRE(!ckv_write(c, 22, CKV_WRITE_REGION, 0, 0, block, &id));
  expected[id] = block;
  REQUIRE(ckv_free(c, ref) == -EBUSY);
  drain();
  std::memset(b, 0xff, 2 * stride);
  for (unsigned j = 0; j < 2; j++)
    for (uint64_t pos = 0; pos < block; pos += piece) {
      auto len = std::min(piece, block - pos);
      REQUIRE(!ckv_read(c, 21 + j, ref, j * stride + pos, pos, len, &id));
      expected[id] = len;
    }
  drain();
  REQUIRE(ckv_read_bytes(c) == 2 * block);
  for (size_t i = 0; i < stride; ++i) {
    REQUIRE(b[i] == (i < block ? i / piece + 1 : 0));
    REQUIRE(b[i + stride] == (i < block ? 200 - i / piece : 0));
  }
  auto stats = ckv_uring_counters(c);
  REQUIRE(stats.reads == 48 && stats.writes == 48 && stats.completed == 96);
  REQUIRE(stats.peak == 32 && !stats.outstanding);
  std::printf("SQEs read=%lu write=%lu peak=%u\n", stats.reads, stats.writes,
              stats.peak);
  // A competing write must wait for foreground reads, then make progress.
  REQUIRE(!ckv_write(c, 1, ref, 0, 0, block, &id));
  expected[id] = block;
  REQUIRE(!ckv_read(c, 22, ref, stride, 0, block, &id));
  expected[id] = block;
  ckv_result result{};
  REQUIRE(ckv_poll(c, &result, 1) == 0);
  REQUIRE(ckv_uring_counters(c).writes == 48);
  drain();
  // Truncate the unused tail of the second scratch file to induce short I/O.
  auto second = path / "data/blob_000001.dat";
  fs::resize_file(second, stride);
  REQUIRE(!ckv_read(c, 22, ref, 0, 0, block, &id));
  expected[id] = block;
  drain();
  fs::resize_file(second, stride - piece);
  REQUIRE(!ckv_read(c, 22, ref, 0, 0, block, &id));
  int rc = 0;
  do {
    rc = ckv_poll(c, &result, 1);
  } while (!rc);
  REQUIRE(rc == 1 && result.request_id == id && result.status == -EIO &&
          !result.completed_bytes);
  REQUIRE(!ckv_uring_counters(c).outstanding);
  fs::resize_file(second, file::blob_size);
  REQUIRE(!ckv_free(c, ref));
  owner.reset();
  state.save({{0, 1, "key-a", {21}}});  // A, generation 2
  state.save({{1, 2, "key-b", {22}}});  // B, generation 3
  device.reset();
  auto meta = path / "metadata";
  fs::resize_file(meta / "snapshot_B.dat", 4097);
  device = open_snapshot_device(cfg, name);
  Snapshot recovered(*device, 22, 1, identity);
  auto rows = recovered.load();
  REQUIRE(rows.size() == 1 && rows[0].key == "key-a" &&
          rows[0].extents.at(0) == 21);
  device.reset();
  for (auto filename : {"snapshot_A.dat", "snapshot_B.dat"})
    fs::resize_file(meta / filename, 0);
  device = open_snapshot_device(cfg, name);
  bool rejected = false;
  try {
    Snapshot(*device, 22, 1, identity).load();
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  REQUIRE(rejected);
  std::printf(
      "PASS block=%lu chunk=%lu stride=%lu cross-file, padding, CQE, snapshot "
      "recovery\n",
      block, piece, stride);
}
int main() try {
  run(48 * MiB);
  run(47 * MiB);
} catch (const std::exception& e) {
  std::fprintf(stderr, "uring test: %s\n", e.what());
  return 1;
}
