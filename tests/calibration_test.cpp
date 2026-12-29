// SPDX-License-Identifier: Apache-2.0
// No CUDA, SPDK environment, disks or NVMe access required.
#include "model_fixture.h"
#include "blob.h"
#include "ckv/flight.h"
#include "../cascadekv-core/storage/calibration.h"
#include <array>
#include <fstream>
#include <unistd.h>

namespace {
using namespace ckv;
using namespace ckv::calibration;
void check(bool ok) {
  if (!ok) throw std::runtime_error("calibration check failed");
}
template <class F>
void reject(F action) {
  try { action(); }
  catch (const std::exception&) { return; }
  throw std::runtime_error("expected rejection");
}
void lifecycle() {
  char path[] = "/tmp/ckv-probe-XXXXXX";
  int fd = mkstemp(path);
  check(fd >= 0);
  close(fd);
  TestModel model;
  auto budget =
      [&](bool replicated, const char* extra = "", uint64_t bytes = 8 * MiB) {
        std::ofstream(path)
            << R"({"devices":["ffff:ff:1f.7"],"cores":[0,1],)"
            << R"("snapshot_core":2,"ranks":2,"capacity_gib":1,"shm_id":1,)"
            << R"("model_config":)"
            << (replicated ? model.mla(bytes / 16384, 24, 8)
                           : model.gqa(bytes / 16384, 2, 16))
            << R"(,"offset_mib":1,"allow_raw_nvme":true,"read_priority":false)"
            << extra << "}";
        return Profile::load(path);
      };
  auto profile = [&](unsigned tp, const std::filesystem::path& config) {
    std::ofstream out(path);
    out << R"({"devices":["ffff:ff:1f.7"],"cores":[)";
    for (unsigned i = 0; i < tp; ++i) out << (i ? "," : "") << i;
    out << R"(],"snapshot_core":)" << tp << R"(,"ranks":)" << tp
        << R"(,"capacity_gib":1,"shm_id":1,"model_config":)" << config
        << R"(,"offset_mib":1,"allow_raw_nvme":true,"read_priority":false})";
    out.close();
    return Profile::load(path);
  };
  auto mla = profile(1, model.mla(27, 512, 64));
  for (unsigned tp : {1u, 2u, 4u, 8u}) {
    auto page = profile(tp, model.gqa(48, 8, 128));
    check(page.pages() && page.staging.total == (20ull << 30) * tp);
    auto split = page.staging.split_plan(page, 8);
    check(split.private_bytes && split.windows);
    check(split.private_bytes * tp + page.staging.shared_bytes +
              split.windows * page.disk_bytes() <=
          page.staging.total);
    auto session = profile(tp, model.mla(27, 512, 64));
    check(session.staging.total == (20ull << 30) * tp);
    check(session.single_mla() && session.shards() == 1);
    check(session.storage_identity() == mla.storage_identity());
  }
  for (unsigned tp : {3u, 5u, 6u, 7u, 16u})
    reject([&] { profile(tp, model.mla(27, 512, 64)); });
  for (bool replicated : {false, true}) {
    auto plain = budget(replicated, R"(,"auto_calibrate":false)");
    check(!plain.sizing.ssd_count && plain.calibration_file.empty());
    check(plain.chunk_bytes() == MiB);
    auto tiny = budget(replicated, R"(,"auto_calibrate":false)", MiB / 2);
    check(tiny.chunk_bytes() == tiny.block_bytes && tiny.block_bytes < MiB);
  }
  auto empty = budget(false, R"(,"auto_calibrate":false,"chunk_sizing":{})");
  check(empty.chunk_bytes() == MiB && empty.calibration_file.empty());
  auto pending = budget(false,
      R"(,"auto_calibrate":true,"chunk_sizing":{"method":"calibrated"})");
  check(!pending.sizing.ssd_count && !pending.calibration_file.empty());
  auto measured = budget(false, R"(,"auto_calibrate":true,"chunk_sizing":{)"
      R"("ssd_gib_s":6.865,"h2d_gib_s":24.765,"control_us":2.159,)"
      R"("dseq_kib":128,"dseq_max_kib":8192})", 48 * MiB);
  check(measured.calibration_file.empty() && measured.sizing.ssd_count == 1);
  check(measured.chunk_bytes() == 2 * MiB);
  // ckv-calibrate must ignore previous measurements and probe from scratch.
  Json input(json_object_from_file(path), json_object_put);
  check(bool(input));
  auto offline = Profile::from_config({input.get()}, nullptr);
  check(!offline.sizing.ssd_count && offline.calibration_file.empty());
  check(offline.devices == measured.devices);
  reject([&] { budget(false, R"(,"chunk_sizing":{"control_us":1})"); });
  reject([&] { budget(false, R"(,"chunk_sizing":{"method":"legacy"})"); });
  check(budget(false).capacity == 64);
  check(budget(true).capacity == 128);
  auto defaults = budget(false);
  auto small = budget(false, R"(,"staging_gib":1)");
  check(defaults.staging.total == (40ull << 30) &&
        defaults.staging.private_bytes && defaults.staging.writes == 64);
  check(!defaults.staging.explicit_budget && small.staging.explicit_budget);
  check(small.storage_identity() == defaults.storage_identity());
  check(small.identity() != defaults.identity());
  check(small.staging.writes == 32 && small.staging.private_bytes == 256 * MiB);
  auto scatter = budget(true);
  check(scatter.staging.mla_slots == 128);
  check(!scatter.mla_batch_dma && scatter.mla_restore_high_priority);
  auto batch = budget(true, R"(,"mla_batch_dma":true)");
  check(batch.mla_batch_dma && batch.mla_restore_high_priority);
  check(batch.storage_identity() == scatter.storage_identity());
  check(batch.identity() != scatter.identity());
  for (auto bytes : std::array<uint64_t, 3>{8 * MiB, 7776 * 1024, 24 * MiB}) {
    for (bool mla : {false, true}) {
      auto p = budget(mla, R"(,"staging_gib":1)", bytes);
      auto charge = [](uint64_t n) { return (n + staging_page - 1) / staging_page * staging_page; };
      auto written = charge(p.staging.writes * p.shards() * bytes);
      auto shared = charge(p.staging.mla_slots *
                           (bytes + fence_count(bytes) * sizeof(ReadFence)));
      auto priv = charge(p.staging.private_bytes) * p.ranks;
      check(p.staging.total == (1ull << 30) && written && bool(shared) == mla);
      check(priv && !(p.staging.private_bytes % bytes));
      check(written + shared + priv <= p.staging.total);
    }
  }
  reject([&] { budget(false, R"(,"staging_gib":0)"); });
  reject([&] { budget(false, R"(,"staging_gib":true)"); });
  reject([&] { budget(false, R"(,"staging_gib":1)", 512 * MiB); });
  reject([&] { budget(true, R"(,"staging_gib":1)", 256 * MiB); });
  std::ofstream(path)
      << R"({"devices":["ffff:ff:1f.7"],"cores":[0],"snapshot_core":1,"ranks":1,"capacity":4,"shm_id":1,"model_config":)"
      << model.gqa(16, 4, 128)
      << R"(,"offset_mib":1,"allow_raw_nvme":true,"read_priority":true,"auto_calibrate":true})";
  char name[] = "ckv-meta", socket[] = "/tmp/meta.sock";
  char create[] = "--create-blobstore";
  char automatic[] = "--auto-calibrate";
  char* args[] = {name, create, path, socket};
  auto fresh = Profile::service(4, args);
  args[1] = automatic;
  auto probe = Profile::service(4, args);
  char* normal[] = {name, path, socket};
  auto load = Profile::service(3, normal);
  unlink(path);
  check(!probe.calibration_file.empty() && !probe.create_blobstore);
  check(!load.calibration_file.empty() && !load.create_blobstore);
  check(fresh.create_blobstore);
  check(fresh.storage_identity() == load.storage_identity());

  std::array<char, 4096 * 5> media{};
  std::array<char, 4096> buf{};
  size_t reads = 0;
  auto init = [&](const Profile& cfg) {
    reads = 0;
    return initialize_pool(cfg, 5, buf.data(), buf.size(), [&](auto pos, auto n) {
      check(pos == 0 && n == 1);
      ++reads;
      std::memcpy(buf.data(), media.data() + pos * 4096, n * 4096);
    });
  };
  reject([&] { init(load); });
  reject([&] { init(probe); });
  check(init(fresh) && reads == 1);
  media.back() = 1;
  check(init(fresh) && reads == 1);
  std::memcpy(media.data(), "non-spdk", 8);
  check(init(fresh) && reads == 1);
  reject([&] { init(load); });
  std::memcpy(media.data(), "SPDKBLOB", 8);
  check(!init(load) && reads == 1);
  reject([&] { init(fresh); });
  check(reads == 1);
  reject([&] {
    initialize_pool(fresh, 5, buf.data(), buf.size(), [](auto, auto) {
      throw std::runtime_error("simulated superblock read failure");
    });
  });
}
void sweep() {
  Options opt;
  opt.rounds = 2;
  Plan p(128 << 10, 2, 48 * MiB, 32, opt);
  check(p.reference == 256 * 1024 && p.staging() == 256 * MiB);
  reject([&] { Plan bad(128 << 10, 2, 128 << 10, 32, opt); });
  std::vector<size_t> order;
  auto result = measure(p, {23, 100}, [&](size_t size, double duration) {
    if (duration == .032) order.push_back(size);
    else check(size == p.reference);
    return Sample{size == MiB ? 20.0 : size == MiB / 2 ? 19.5 : 17.0, 200};
  });
  auto expected = p.sizes;
  expected.insert(expected.end(), p.sizes.rbegin(), p.sizes.rend());
  check(order == expected && result.ssd_gib_s == 20);
  check(result.dseq_kib == 256 && result.dseq_max_kib == 512);
  Json obj(json_object_new_object(), json_object_put);
  fields(obj.get(), result);
  auto parsed = Config{obj.get()}.sizing(2, 128);
  check(select_chunk_size(48 * MiB, parsed).bytes == MiB);
}
}  // namespace
int main() {
  lifecycle();
  sweep();
}
