// SPDX-License-Identifier: Apache-2.0
#include "ckv/profile.h"
#include <fstream>
#include <cstdio>
#include <unistd.h>

using namespace ckv;
constexpr uint64_t MiB = 1 << 20;
void expect(bool ok) {
  if (!ok) throw std::runtime_error("paper chunk test failed");
}
void test_window() {
  // Replay the two 2x PM1743 scans, ordered from 256 KiB to 8 MiB.
  auto q = sequential_window({18.49, 19.59, 19.56, 17.86, 17.65, 16.99}, .95);
  expect(q.first == 1 && q.last == 2);
  ChunkSizingInputs p{q.peak, 23.156, 11.102, 128ull << q.first, 2, 128, 128ull << q.last};
  auto c = select_chunk_size(48 * MiB, p);
  expect(c.minimum == MiB / 2 && c.target > 3 * MiB && c.bytes == MiB);
  expect(select_chunk_size(256 * 1024, p).bytes == MiB / 4);
  p.control_us = .001;
  expect(select_chunk_size(48 * MiB, p).bytes == MiB / 2);
  auto d = sequential_window({17.32, 18.31, 18.15, 17.67, 17.38, 17.52}, .95);
  expect(d.first == 1 && d.last == 3);
  p = {d.peak, 23.132, 10.883, 128ull << d.first, 2, 128, 128ull << d.last};
  expect(select_chunk_size(7776 * 1024, p).bytes == 2 * MiB);
  // Aggregate throughput exactly at the threshold qualifies on both sides.
  auto edge = sequential_window({19, 20, 19}, .95);
  expect(edge.first == 0 && edge.last == 2 && edge.peak == 20);
  // Do not jump across a dip, even when a larger size ties the peak.
  auto dip = sequential_window({20, 19, 18.99, 20}, .95);
  expect(dip.first == 0 && dip.last == 1);
  auto exact = sequential_window({19, 20, 20, 19}, 1.0);
  expect(exact.first == 1 && exact.last == 2);
  auto rejects = [](std::vector<double> rates, double threshold) {
    try {
      sequential_window(rates, threshold);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  expect(rejects({}, .95) && rejects({20, 0}, .95));
  expect(rejects({20, -1}, .95) && rejects({20, NAN}, .95));
  expect(rejects({20}, 0) && rejects({20}, 1.01));
  // Only measured sizes are eligible, even for a three-member array.
  p = {8, 16, 100, 128, 3, 128, 256};
  expect(select_chunk_size(48 * MiB, p).bytes == 768 * 1024);
  expect(select_chunk_size(640 * 1024, p).bytes == 384 * 1024);
}

int main() try {
  test_window();
  // 16 MiB * 1/65536 s * 16 GiB/s = (2 MiB)^2.
  ChunkSizingInputs p{8, 16, 15.2587890625, 128, 2, 128};
  auto c = select_chunk_size(16 * MiB, p);
  expect(c.optimum == 2 * MiB && c.minimum == MiB / 4 &&
         c.target == c.optimum && c.bytes == 2 * MiB);
  std::swap(p.ssd_gib_s, p.h2d_gib_s);
  expect(select_chunk_size(16 * MiB, p).bytes == c.bytes);
  p.ssd_count = 4;
  p.dseq_kib = 1024;
  c = select_chunk_size(16 * MiB, p);
  expect(c.minimum == 4 * MiB && c.target == c.minimum && c.bytes == c.minimum);
  expect(select_chunk_size(96 * 1024, p).bytes == 96 * 1024);
  p.ssd_count = 3;
  p.dseq_kib = 128;
  expect(select_chunk_size(16 * MiB, p).bytes % (384 * 1024) == 0);
  p = {1, 1, .001, 4, 1, 4};
  // The optimum is about 7.2 KiB. There is no block/32 sizing floor.
  expect(select_chunk_size(48 * MiB, p).bytes == 8192);
  p = {8, 16, .25, 128, 2, 128};
  expect(select_chunk_size(48 * MiB, p).bytes == MiB / 2);
  p.ssd_count = 3;
  expect(select_chunk_size(48 * MiB, p).bytes == 768 * 1024);
  char path[] = "/tmp/ckv-paper-XXXXXX";
  int fd = mkstemp(path);
  expect(fd >= 0);
  close(fd);
  auto uncalibrated = [&](uint64_t bytes, int qd, const char* extra) {
    std::ofstream(path) << R"({"backend":"io_uring","storage_path":"/tmp/test",)"
        << R"("cores":[0],"ranks":1,"capacity":1,"snapshot_core":1,)"
        << R"("read_priority":true,"block_bytes":)" << bytes
        << R"(,"read_qd":)" << qd << extra << "}";
    return Profile::load(path);
  };
  for (auto qd : {1, 32, 128}) {
    auto full = uncalibrated(48 * MiB, qd, "");
    expect(full.chunk_bytes() == MiB && full.block_bytes / full.chunk_bytes() == 48);
    expect(uncalibrated(48 * MiB, qd, R"(,"chunk_sizing":{})").chunk_bytes() == MiB);
    auto mla = uncalibrated(7776 * 1024, qd, "");
    expect(mla.chunk_bytes() == MiB && mla.block_bytes % MiB == 608 * 1024);
    for (auto unsupported : {MiB / 2, 1024 * MiB}) {
      bool rejected = false;
      try { uncalibrated(unsupported, qd, ""); }
      catch (const std::invalid_argument&) { rejected = true; }
      expect(rejected);
    }
  }
  auto bare = uncalibrated(48 * MiB, 32, R"(,"chunk_sizing":{"method":"paper"})");
  expect(bare.chunk_bytes() == MiB);
  auto inferred = uncalibrated(48 * MiB, 32,
      R"(,"chunk_sizing":{"control_us":0.25,"ssd_gib_s":8,"h2d_gib_s":16,)"
      R"("dseq_kib":128,"ssd_count":2,"stripe_kib":128})");
  expect(inferred.chunk_bytes() == MiB / 2);
  for (auto extra : {R"(,"chunk_sizing":{"method":"legacy"})",
                     R"(,"chunk_sizing":{"seq_kib":1024})",
                     R"(,"chunk_sizing":{"control_us":20})",
                     R"(,"chunk_sizing":{"method":"unknown"})",
                     R"(,"chunk_sizing":null)"}) {
    bool rejected = false;
    try {
      uncalibrated(48 * MiB, 32, extra);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    expect(rejected);
  }
  auto load = [&](int qd, const char* fields) {
    std::ofstream(path) << R"({"backend":"io_uring","storage_path":"/tmp/test",)"
        << R"("cores":[0],"ranks":1,"capacity":1,"snapshot_core":1,)"
        << R"("read_priority":true,"block_bytes":7962624,"read_qd":)" << qd
        << R"(,"chunk_sizing":{"method":"paper","ssd_count":2,"stripe_kib":128,)"
        << R"("ssd_gib_s":22,"h2d_gib_s":24,"dseq_kib":128,)" << fields << "}}";
    return Profile::load(path);
  };
  auto a = load(1, R"("control_us":20)");
  auto b = load(128, R"("control_us":20)");
  expect(a.chunk_bytes() == 2 * MiB && a.chunk_bytes() == b.chunk_bytes());
  expect(a.slot_bytes() % a.chunk_bytes() == 1632 * 1024);
  expect(a.storage_identity() == b.storage_identity());
  auto limited = load(32, R"("control_us":20,"dseq_max_kib":512)");
  expect(limited.chunk_bytes() == MiB);
  for (auto v : {"0", "null", "64", "384", "1.5"}) {
    bool invalid = false;
    try {
      load(32, (std::string(R"("control_us":20,"dseq_max_kib":)") + v).c_str());
    } catch (const std::invalid_argument&) {
      invalid = true;
    }
    expect(invalid);
  }
  for (auto s : {R"("ignore":1)", R"("control_us":0)", R"("control_us":null)",
                 R"("control_us":20,"seq_kib":1024)", R"("control_us":"20")"}) {
    bool bad = false;
    try {
      load(32, s);
    } catch (const std::invalid_argument& e) {
      std::string msg(e.what());
      expect(msg.find("Remove incomplete chunk_sizing") != std::string::npos);
      expect(msg.find("ckv-calibrate io.json > io.calibrated.json") != std::string::npos);
      expect(msg.find("1 MiB fallback") != std::string::npos);
      expect(msg.find("control_us") != std::string::npos ||
             msg.find("seq_kib") != std::string::npos);
      bad = true;
    }
    expect(bad);
  }
  unlink(path);
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
