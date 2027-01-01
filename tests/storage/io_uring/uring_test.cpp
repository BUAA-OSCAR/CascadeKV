// SPDX-License-Identifier: Apache-2.0
// Standalone test only creates files under a new temporary directory.
#include "model_fixture.h"
#include "file_blob.h"
#include "ckv/snapshot.h"
#include "stats.h"
#include "ckv/io.h"
#include <filesystem>
#include <fcntl.h>
#include <sys/resource.h>
#include <fstream>
#include <cstdio>
#include <cstring>
#include <map>
#include <chrono>
#include <thread>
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
void descriptor_limit() {
  Scratch tmp;
  TestModel model;
  auto config = tmp.path / "io.json", path = tmp.path / "store";
  // Sparse files exercise a large directory without reserving 40 GiB.
  constexpr unsigned count = 40, blocks = 21;
  std::ofstream(config)
      << R"({"backend":"io_uring","storage_path":)" << path
      << R"(,"model_config":)" << model.gqa(48, 8, 128)
      << R"(,"capacity":)" << count * blocks
      << R"(,"read_qd":32,"ranks":1,"read_priority":true,"cores":[0],"snapshot_core":1})";
  auto cfg = Profile::load(config.c_str());
  fs::create_directories(path / "data");
  {
    file::Fd root(open(path.c_str(), O_DIRECTORY), "root");
    file::PoolFiles(root, cfg).create_layout(root, cfg);
    for (unsigned i = 0; i < count; ++i) {
      char name[64];
      snprintf(name, sizeof(name), "data/blob_%06u.dat", i);
      std::ofstream(path / name).close();
      fs::resize_file(path / name, blocks * cfg.disk_bytes());
    }
  }
  rlimit saved{};
  REQUIRE(!getrlimit(RLIMIT_NOFILE, &saved));
  rlimit limited{std::min<rlim_t>(saved.rlim_cur, 24), saved.rlim_max};
  REQUIRE(!setrlimit(RLIMIT_NOFILE, &limited));
  file::Pool pool(cfg, "limit", true);
  {
    auto fd = pool.open_blob(0);
    int flags = fcntl(fd, F_GETFL);
    REQUIRE(flags >= 0 && (flags & O_DIRECT) && !(flags & O_NONBLOCK));
  }
  ckv_io_t* c = nullptr;
  REQUIRE(!ckv_open(config.c_str(), 0, 1, "limit", &c));
  std::unique_ptr<ckv_io_t, decltype(&ckv_close)> owner(c, ckv_close);
  auto open_blobs = [&] {
    unsigned n = 0;
    for (auto& entry : fs::directory_iterator("/proc/self/fd"))
      if (fs::read_symlink(entry).parent_path() == path / "data") ++n;
    return n;
  };
  REQUIRE(!open_blobs());
  void* buf;
  uint64_t ref, id;
  REQUIRE(!ckv_alloc(c, cfg.block_bytes, &buf, &ref));
  // More independent reads than available descriptors. Each uses a distinct
  // slice of the buffer. Descriptor pressure must subside as CQEs arrive.
  auto chunk = cfg.chunk_bytes();
  REQUIRE(count * chunk <= cfg.block_bytes);
  for (unsigned i = 0; i < count; ++i) {
    REQUIRE(!ckv_read(c, cfg.tagged(1 + i * blocks), ref, i * chunk, i * chunk,
                      chunk, &id));
  }
  REQUIRE(!open_blobs());
  for (unsigned done = 0; done < count;) {
    ckv_result results[4];
    int n = ckv_poll(c, results, 4);
    REQUIRE(n >= 0 && n <= 4);
    for (int i = 0; i < n; ++i)
      REQUIRE(!results[i].status && results[i].completed_bytes == chunk);
    done += n;
  }
  auto stats = ckv_uring_counters(c);
  REQUIRE(stats.reads == count && stats.peak < limited.rlim_cur);
  REQUIRE(!open_blobs());
  // Sibling reads share one descriptor until the last CQE is consumed.
  for (unsigned i = 0; i < 4; ++i)
    REQUIRE(!ckv_read(c, cfg.tagged(1), ref, i * chunk, i * chunk, chunk, &id));
  ckv_result siblings[4];
  REQUIRE(ckv_poll(c, siblings, 4) == 0 && open_blobs() == 1);
  for (int left = 4; left;) {
    int n = ckv_poll(c, siblings, 4);
    REQUIRE(n >= 0 && n <= left);
    for (int i = 0; i < n; ++i) REQUIRE(!siblings[i].status);
    left -= n;
  }
  REQUIRE(!open_blobs());
  auto read_last = [&] {
    REQUIRE(!ckv_read(c, cfg.tagged(cfg.capacity), ref, 0, 0, cfg.chunk_bytes(), &id));
    REQUIRE(!open_blobs());
    ckv_result result{};
    int rc;
    do {
      rc = ckv_poll(c, &result, 1);
    } while (!rc);
    REQUIRE(rc == 1 && result.request_id == id && !open_blobs());
    return result.status;
  };
  REQUIRE(!read_last());
  auto last = path / "data/blob_000039.dat";
  auto active = pool.open_blob(count - 1);
  fs::rename(last, path / "original");
  std::ofstream(last).close();
  fs::resize_file(last, blocks * cfg.disk_bytes());
  try {
    pool.ensure_blob(count - 1, active);
    REQUIRE(false);
  } catch (const std::runtime_error& e) {
    REQUIRE(std::string(e.what()).find("changed data blob") !=
            std::string::npos);
  }
  active = {};
  REQUIRE(read_last() == -EIO);
  REQUIRE(!ckv_free(c, ref));
  REQUIRE(!setrlimit(RLIMIT_NOFILE, &saved));
}
void run(uint64_t block, uint64_t expected_piece, uint64_t last,
         double control_us = 0, bool priority = true) {
  const auto capacity = last + 1;
  Scratch tmp;
  const auto config = tmp.path / "io.json";
  auto path = tmp.path / "store";
  TestModel model;
  std::ofstream file_config(config);
  file_config << R"({"backend":"io_uring","storage_path":)" << path
              << R"(,"model_config":)"
              << (block == 48 * MiB ? model.gqa(48, 8, 128)
                                    : model.mla(27, 512, 64))
              << R"(,"capacity":)" << capacity << R"(,"read_qd":32,"ranks":1,
         "read_priority":)"
              << std::boolalpha << priority
              << R"(,"cores":[0],"snapshot_core":1)";
  if (control_us)
    std::ofstream(tmp.path / "calibration.json") << R"({"ssd_gib_s":8,)"
                << R"("h2d_gib_s":16,"dseq_kib":128,"ssd_count":2,)"
                << R"("stripe_kib":128,"control_us":)" << control_us << "}";
  file_config << "}";
  file_config.close();
  auto cfg = Profile::load(config.c_str());
  auto base = [&] {
    std::ifstream in(config);
    return std::string(std::istreambuf_iterator<char>(in), {});
  }();
  base.pop_back();
  std::ofstream(config)
      << base << R"(,"mla_batch_dma":true,"mla_restore_high_priority":false})";
  auto batch = Profile::load(config.c_str());
  REQUIRE(batch.identity() == cfg.identity());
  REQUIRE(batch.storage_identity() == cfg.storage_identity());
  std::ofstream(config) << base << "}";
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
  Snapshot state(*device, capacity, identity);
  REQUIRE(state.load().empty());
  ckv_io_t* c = nullptr;
  REQUIRE(!ckv_open(config.c_str(), 0, 1, name.c_str(), &c));
  std::unique_ptr<ckv_io_t, decltype(&ckv_close)> owner(c, ckv_close);
  ckv_layout layout{};
  REQUIRE(!ckv_get_layout(c, &layout));
  REQUIRE(layout.block_bytes == stride && layout.read_qd == 32);
  REQUIRE(layout.split.map && layout.split.unmap);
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
  REQUIRE(ckv_read(c, cfg.tagged(1), ref, 1, 0, piece, &id) == -EINVAL);
  REQUIRE(ckv_read(c, cfg.tagged(capacity + 1), ref, 0, 0, piece, &id) == -EINVAL);
  auto first = path / "data/blob_000000.dat";
  auto second = path / "data/blob_000001.dat";
  REQUIRE(fs::file_size(first) == last * block);
  REQUIRE(fs::file_size(second) == block);
  // Keep the adjacent slot intact while writing a non-full final piece.
  b[block] = 0xa5;
  shared[block] = 0xa5;
  REQUIRE(!ckv_write(c, cfg.tagged(last), ref, 0, 0, block, &id));
  expected[id] = block;
  REQUIRE(!ckv_write(c, cfg.tagged(capacity), CKV_WRITE_REGION, 0, 0, block, &id));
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
      REQUIRE(!ckv_read(c, cfg.tagged(last + j), ref, j * stride + pos, pos, len, &id));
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
  // A competing write must wait for foreground reads, then make progress.
  REQUIRE(!ckv_write(c, cfg.tagged(1), ref, 0, 0, block, &id));
  expected[id] = block;
  REQUIRE(!ckv_read(c, cfg.tagged(capacity), ref, stride, 0, block, &id));
  expected[id] = block;
  ckv_result result{};
  REQUIRE(ckv_poll(c, &result, 1) == 0);
  REQUIRE(ckv_uring_counters(c).writes ==
          count + (priority ? 0 : std::min<uint64_t>(32, count / 2)));
  drain();
  if (priority) {
    // An aged write gets one credit even when reads could fill the ring.
    auto writes = ckv_uring_counters(c).writes;
    REQUIRE(!ckv_write(c, cfg.tagged(1), ref, 0, 0, block, &id));
    expected[id] = block;
    REQUIRE(!ckv_read(c, cfg.tagged(capacity), ref, stride, 0, block, &id));
    expected[id] = block;
    REQUIRE(ckv_poll(c, &result, 1, WritePressure::Aged) == 0);
    REQUIRE(ckv_uring_counters(c).writes == writes + 1);
    drain();
  }
  // EOF on the payload boundary is valid. A missing 4 KiB must fail.
  REQUIRE(!ckv_read(c, cfg.tagged(capacity), ref, 0, 0, block, &id));
  expected[id] = block;
  drain();
  fs::resize_file(second, block - 4096);
  REQUIRE(!ckv_read(c, cfg.tagged(capacity), ref, 0, 0, block, &id));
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
  state.save({{0, 1, "key-a", cfg.tagged(last)}});      // A, generation 2
  state.save({{1, 2, "key-b", cfg.tagged(capacity)}});  // B, generation 3
  device.reset();
  REQUIRE(fs::exists(path / "layout"));
  auto wrong = cfg;
  wrong.format = cfg.pages() ? Profile::Format::Mla : Profile::Format::Pages;
  if (wrong.pages()) wrong.kv_heads = 8;
  bool mixed = false;
  try {
    open_snapshot_device(wrong, name);
  } catch (const std::runtime_error& e) {
    mixed = std::string(e.what()).find("incompatible KV geometry") != std::string::npos;
  }
  REQUIRE(mixed && !fs::exists(path / "calibration.json"));
  auto pages = cfg;
  pages.format = Profile::Format::Pages;
  pages.kv_heads = 8;
  pages.block_bytes = 48 * MiB;
  for (uint32_t tp : {1u, 2u, 4u, 8u}) {
    auto session = pages;
    session.ranks = tp;
    session.block_bytes /= tp;
    REQUIRE(session.storage_identity() == pages.storage_identity());
    REQUIRE(session.shards() == tp);
    REQUIRE(session.disk_bytes() == 48 * MiB);
    REQUIRE(session.physical(session.tagged(5)) == 5);
    REQUIRE(session.writer_tp(session.tagged(5)) == tp);
    REQUIRE(Profile::page_tp(tp));
  }
  {
    Scratch page_tmp;
    pages.storage_path = (page_tmp.path / "pages").string();
    pages.capacity = 2;
    auto page_device = open_snapshot_device(pages, name + "-pages");
    const auto page_key = pages.storage_identity();
    Snapshot s(*page_device, 2, page_key);
    for (uint64_t tp : {1, 2, 4, 8}) {
      auto ref = Profile::pack_extent(tp, 2);
      bool rejected = false;
      try {
        page_device->runtime_id((tp << 32) | 2);
      } catch (const std::runtime_error&) {
        rejected = true;
      }
      REQUIRE(rejected);
      REQUIRE(page_device->runtime_id(page_device->persistent_id(ref)) == ref);
    }
    auto invalid = [&](const std::vector<IndexRow>& rows) {
      try {
        s.save(rows);
      } catch (const std::runtime_error&) {
        return true;
      }
      return false;
    };
    REQUIRE(invalid({{0, 1, "bad-tp", (3ull << 56) | 1}}));
    REQUIRE(invalid(
        {{0, 1, "reserved", Profile::pack_extent(1, 1) | (1ull << 32)}}));
    REQUIRE(invalid({{0, 1, "no-tp", 1}}));
    REQUIRE(invalid(
        {{0, 1, "a", (1ull << 56) | 1}, {1, 2, "alias", (8ull << 56) | 1}}));
  }
  REQUIRE(!Profile::page_tp(0) && !Profile::page_tp(3) && !Profile::page_tp(16));
  {
    auto latent = cfg;
    latent.format = Profile::Format::Mla;
    latent.block_bytes = 7962624;
    latent.sizing = {};
    auto two = latent;
    two.ranks = 2;
    two.cores.push_back(2);
    two.sizing = {8, 16, .25, 256, 2, 128, 256};
    REQUIRE(two.storage_identity() == latent.storage_identity());
    REQUIRE(two.identity() != latent.identity());
    REQUIRE(two.disk_bytes() == latent.disk_bytes());
    REQUIRE(two.extent_count() == capacity);
    REQUIRE(two.shards() == 1);
    two.ranks = 1;
    two.block_bytes = latent.block_bytes;
    REQUIRE(two.identity() != latent.identity());
    REQUIRE(two.storage_identity() == latent.storage_identity());
  }
  device = open_snapshot_device(cfg, name);
  bool wrong_layout = false;
  try {
    auto mismatch = identity + "/other";
    Snapshot(*device, capacity, mismatch).load();
  } catch (const std::runtime_error&) {
    wrong_layout = true;
  }
  REQUIRE(wrong_layout);
  device.reset();
  auto meta = path / "metadata";
  fs::resize_file(meta / "snapshot_B.dat", 4097);
  device = open_snapshot_device(cfg, name);
  Snapshot recovered(*device, capacity, identity);
  auto rows = recovered.load();
  REQUIRE(rows.size() == 1 && rows[0].key == "key-a" &&
          rows[0].extent == cfg.tagged(last));
  device.reset();
  for (auto filename : {"snapshot_A.dat", "snapshot_B.dat"})
    fs::resize_file(meta / filename, 0);
  device = open_snapshot_device(cfg, name);
  bool rejected = false;
  try {
    Snapshot(*device, capacity, identity).load();
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  REQUIRE(rejected);
  std::printf(
      "PASS block=%lu chunk=%lu stride=%lu cross-file, exact tail, CQE, snapshot "
      "recovery\n",
      block, piece, stride);
}
void staging_budget() {
  Scratch tmp;
  auto path = tmp.path / "budget.json";
  TestModel model;
  auto profile = [&](bool mla, std::string fields) {
    std::ofstream out(path);
    out << R"({"backend":"io_uring","storage_path":)" << (tmp.path / "pool")
        << R"(,"capacity":8192,"ranks":2,"cores":[0,1],"snapshot_core":2,)"
        << R"("read_priority":true,)"
        << R"("model_config":)"
        << (mla ? model.mla(27, 512, 64) : model.gqa(48, 8, 128)) << fields
        << "}";
    out.close();
    return Profile::load(path.c_str());
  };
  auto original = profile(true, "");
  REQUIRE(original.staging.total == (40ull << 30));
  REQUIRE(!original.staging.explicit_budget && original.staging.private_bytes);
  REQUIRE(original.identity() ==
          profile(true, R"(,"staging_gib":40)").identity());
  REQUIRE(original.replicated() && original.shards() == 1);
  REQUIRE(profile(true, R"(,"mla_balanced_reads":true)").identity() == original.identity());
  auto check_total = [](const Profile& p) {
    auto used = file::split_offset(p, 0);
    REQUIRE(used == p.staging.shared_bytes);
    for (uint32_t r = 0; r < p.ranks; ++r) used += p.private_for(r);
    REQUIRE(used <= p.staging.total);
    return used;
  };
  check_total(original);
  REQUIRE(profile(false, "").staging.total == (40ull << 30));
  auto q = profile(false, R"(,"staging_gib":50)");
  REQUIRE(!q.staging.read_windows && q.staging.writes == 21);
  REQUIRE(q.private_for(0) == 1045 * 24 * MiB && q.private_for(1) == q.private_for(0));
  REQUIRE(q.staging.total - check_total(q) < 2 * q.block_bytes);
  REQUIRE(q.pages() && q.disk_bytes() == 48 * MiB);
  for (uint64_t n : {0u, 1u, 8192u}) {
    auto plan = q.staging.split_plan(q, n);
    REQUIRE(plan.windows <= n && plan.private_bytes > 0);
    REQUIRE(file::split_offset(q, plan.windows) +
                q.ranks * plan.private_bytes <=
            q.staging.total);
    if (!n)
      REQUIRE(!plan.windows && plan.private_bytes == q.staging.private_bytes);
    else
      REQUIRE(plan.windows && plan.private_bytes < q.staging.private_bytes);
  }
  auto d = profile(true, R"(,"staging_gib":50)");
  REQUIRE(d.staging.read_windows == 5848 && d.staging.writes == 128);
  REQUIRE(d.private_for(0) == 674 * d.block_bytes && d.private_for(1) == 0);
  REQUIRE(original.storage_identity() == d.storage_identity());
  REQUIRE(original.identity() != d.identity());
  check_total(d);
  auto larger = d;
  ++larger.staging.read_windows;
  REQUIRE(file::split_offset(larger, 0) + d.staging.private_bytes >
          d.staging.total);
  auto custom = profile(true, R"(,"staging_gib":20,"mla_read_pool_mib":10240)");
  REQUIRE(custom.staging.read_windows == 1348 && custom.private_for(1) == 0);
  REQUIRE(custom.staging.total - check_total(custom) < custom.block_bytes);
  for (bool mla : {true, false}) {
    auto tiny = profile(mla, R"(,"staging_gib":1)");
    REQUIRE(tiny.staging.writes && tiny.private_for(0) &&
            (!mla || tiny.staging.read_windows));
    check_total(tiny);
  }
  for (auto bad : {R"(,"mla_balanced_reads":false)",
                   R"(,"staging_gib":0)", R"(,"staging_gib":true)",
                   R"(,"staging_gib":1,"mla_read_pool_mib":1024)",
                   R"(,"staging_gib":1,"mla_read_pool_mib":1016)"}) {
    bool rejected = false;
    try { profile(true, bad); } catch (const std::invalid_argument&) { rejected = true; }
    REQUIRE(rejected);
  }
}

// The first submitter claims each chunk of the wider TP1 source.
void shared_pages(bool stall = false) {
  Scratch tmp;
  TestModel model;
  auto path = tmp.path / "io.json";
  std::ofstream out(path);
  out << R"({"backend":"io_uring","storage_path":)" << (tmp.path / "pool")
      << R"(,"model_config":)" << model.gqa(48, 8, 128)
      << R"(,"capacity":2,"ranks":2,"cores":[0,1],"snapshot_core":2,)"
      << R"("read_priority":true})";
  out.close();
  auto cfg = Profile::load(path.c_str());
  auto name = "pages-" + std::to_string(getpid());
  auto device = open_snapshot_device(cfg, name);
  auto ref = Profile::pack_extent(1, 1);
  const auto chunk = cfg.chunk_bytes();
  std::vector<std::unique_ptr<ckv_io_t, decltype(&ckv_close)>> ranks;
  ckv_layout layout{};
  for (unsigned r = 0; r < 2; ++r) {
    ckv_io_t* io = nullptr;
    REQUIRE(!ckv_open(path.c_str(), r, 2, name.c_str(), &io));
    ranks.emplace_back(io, ckv_close);
    REQUIRE(!ckv_get_layout(io, &layout));
  }
  auto submit = [&](unsigned rank, unsigned index, bool wait) {
    uint64_t id;
    auto pos = index * chunk;
    REQUIRE(!ckv_read(ranks[rank].get(), ref, CKV_SPLIT_REGION, pos, pos, chunk,
                      &id));
    REQUIRE(bool(id & CKV_SHARED_WAITER) == wait);
  };
  auto drain = [&](unsigned rank, bool joined) {
    auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    ckv_result result{};
    int n;
    do {
      REQUIRE(std::chrono::steady_clock::now() < end);
      n = ckv_poll(ranks[rank].get(), &result, 1);
    } while (!n);
    REQUIRE(n == 1 && !result.status && result.joined == joined);
  };
  for (unsigned block : {1u, 2u}) {
    ref = Profile::pack_extent(1, block);
    const auto owner = block % 2;
    for (auto& io : ranks) {
      void* ptr = nullptr;
      REQUIRE(!layout.split.map(io.get(), ref, &ptr));
    }
    if (stall) {
      // Rank 1 claims the piece but stops polling. No takeover or second
      // physical read is safe after the claim, even after timeout.
      submit(owner, 0, false);
      submit(1 - owner, 0, true);
      auto* peer = ranks[1 - owner].get();
      ckv_result result{};
      REQUIRE(!ckv_poll(peer, &result, 1));
      std::this_thread::sleep_for(std::chrono::seconds(30));
      REQUIRE(ckv_poll(peer, &result, 1) == 1);
      REQUIRE(result.status == -ETIMEDOUT && result.joined && !result.completed_bytes);
      REQUIRE(!ckv_read_bytes(peer));
      drain(owner, false);
      submit(1 - owner, 0, true);
      drain(1 - owner, true);
      REQUIRE(!ckv_read_bytes(peer));
      REQUIRE(ckv_read_bytes(ranks[owner].get()) == 2 * chunk);
      for (auto& io : ranks) REQUIRE(!layout.split.unmap(io.get(), ref));
      return;
    }
    for (unsigned i = 0; i < 4; ++i) {
      submit(owner, i, false);
      submit(1 - owner, i, true);
      drain(owner, false);
      drain(1 - owner, true);
    }
    REQUIRE(ckv_read_bytes(ranks[owner].get()) == 8 * chunk);
    REQUIRE(ckv_read_bytes(ranks[1 - owner].get()) == (block - 1) * 8 * chunk);
    if (block == 1)
      for (auto& io : ranks) REQUIRE(!layout.split.unmap(io.get(), ref));
  }
  // A different rank can claim the next piece of the same block.
  submit(1, 4, false);
  drain(1, false);
  submit(0, 4, true);
  drain(0, true);
  REQUIRE(ckv_read_bytes(ranks[0].get()) == 8 * chunk);
  REQUIRE(ckv_read_bytes(ranks[1].get()) == 10 * chunk);
  for (auto& io : ranks) REQUIRE(!layout.split.unmap(io.get(), ref));
}

// Vary the first rank per MLA chunk, including the short final chunk.
// Reuse the same shared slot across generations.
void shared_mla(unsigned tp) {
  Scratch tmp;
  TestModel model;
  auto path = tmp.path / "io.json";
  std::ofstream out(path);
  out << R"({"backend":"io_uring","storage_path":)" << (tmp.path / "pool")
      << R"(,"model_config":)" << model.mla(27, 512, 64) << R"(,"capacity":)"
      << tp << R"(,"ranks":)" << tp << R"(,"cores":[)";
  for (unsigned i = 0; i < tp; ++i) out << (i ? "," : "") << i;
  out << R"(],"snapshot_core":)" << tp
      << R"(,"read_priority":true})";
  out.close();
  auto cfg = Profile::load(path.c_str());
  auto name = "mla-" + std::to_string(tp) + "-" + std::to_string(getpid());
  auto device = open_snapshot_device(cfg, name);
  std::vector<std::unique_ptr<ckv_io_t, decltype(&ckv_close)>> ranks;
  for (unsigned r = 0; r < cfg.ranks; ++r) {
    ckv_io_t* io = nullptr;
    REQUIRE(!ckv_open(path.c_str(), r, cfg.ranks, name.c_str(), &io));
    ranks.emplace_back(io, ckv_close);
  }
  const auto chunk = cfg.chunk_bytes();
  std::vector<uint64_t> expected(tp);
  for (uint64_t block = 1; block <= tp; ++block) {
    const uint64_t region = block << 16;
    uint64_t remaining = 0;
    for (uint64_t pos = 0; pos < cfg.block_bytes; pos += chunk) {
      const auto length = std::min(chunk, cfg.block_bytes - pos);
      const unsigned first = (block + pos / chunk + 1) % tp;
      expected[first] += length;
      for (unsigned i = 0; i < tp; ++i) {
        const unsigned r = (first + i) % tp;
        uint64_t id;
        REQUIRE(
            !ckv_read(ranks[r].get(), block, region, pos, pos, length, &id));
        REQUIRE(bool(id & CKV_SHARED_WAITER) == (r != first));
        ++remaining;
      }
    }
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (remaining) {
      REQUIRE(std::chrono::steady_clock::now() < deadline);
      for (unsigned r = 0; r < tp; ++r) {
        ckv_result result{};
        int n = ckv_poll(ranks[r].get(), &result, 1);
        REQUIRE(n >= 0 && !result.status);
        if (n)
          REQUIRE(result.joined == bool(result.request_id & CKV_SHARED_WAITER));
        remaining -= n;
      }
    }
    uint64_t bytes = 0;
    for (const auto& io : ranks) bytes += ckv_read_bytes(io.get());
    REQUIRE(bytes == block * cfg.block_bytes);
    for (unsigned r = 0; r < tp; ++r)
      REQUIRE(ckv_read_bytes(ranks[r].get()) == expected[r]);
  }
}

void layouts() {
  Scratch tmp;
  auto dir = tmp.path / "files";
  auto config = tmp.path / "io.json";
  auto model = tmp.path / "config.json";
  auto load = [&](unsigned tp, const char* size = R"(,"capacity":2)") {
    std::ofstream out(config);
    out << R"({"backend":"io_uring","storage_path":)" << dir
        << R"(,"model_config":)" << model << R"(,"ranks":)" << tp
        << size << R"(,"cores":[)";
    for (unsigned i = 0; i < tp; ++i) out << (i ? "," : "") << i;
    out << R"(],"snapshot_core":)" << tp
        << R"(,"read_priority":true})";
    out.close();
    return Profile::load(config.c_str());
  };
  auto reject = [&](auto op) {
    bool rejected = false;
    try { op(); } catch (const std::exception&) { rejected = true; }
    REQUIRE(rejected);
  };
  std::ofstream(model) << R"({"num_hidden_layers":48,"num_attention_heads":40,"hidden_size":5120,"num_key_value_heads":8})";
  // Generated profiles supply model_config instead of an explicit block size.
  std::ofstream(tmp.path / "calibration.json")
      << R"({"control_us":0.25,"ssd_gib_s":8,"h2d_gib_s":16,)"
      << R"("dseq_kib":128,"ssd_count":2,"stripe_kib":128})";
  auto inferred = load(2, R"(,"capacity_gib":1)");
  REQUIRE(inferred.block_bytes == 24 * MiB && inferred.chunk_bytes() == MiB / 2);
  REQUIRE(load(1).sizing.ssd_count == 2);
  fs::remove(tmp.path / "calibration.json");
  REQUIRE(load(2).chunk_bytes() == MiB);
  auto p = load(1);
  auto q = load(2);
  REQUIRE(p.pages() && p.storage_identity() == q.storage_identity());
  for (unsigned tp : {1u, 2u, 4u, 8u}) {
    auto page = load(tp);
    REQUIRE(page.staging.total == (20ull << 30) * tp);
    auto split = page.staging.split_plan(page, 2);
    REQUIRE(split.windows && split.private_bytes);
    REQUIRE(split.windows * split_span(page) + page.staging.shared_bytes +
                tp * split.private_bytes <=
            page.staging.total);
  }
  auto one = load(1, R"(,"capacity_gib":1)");
  REQUIRE(one.capacity == 21);
  REQUIRE(one.storage_identity() ==
          load(2, R"(,"capacity":21)").storage_identity());
  REQUIRE(load(2, R"(,"capacity_gib":512)").capacity == 10922);
  for (auto invalid : {"", R"(,"capacity":2,"capacity_gib":1)",
                       R"(,"capacity_gib":0)", R"(,"capacity_gib":-1)",
                       R"(,"capacity_gib":true)", R"(,"capacity_gib":0.5)",
                       R"(,"capacity_gib":2147483648)", R"(,"capacity_gib":17179869184)"})
    reject([&] { load(1, invalid); });
  std::ofstream(model) << R"({"num_hidden_layers":48,"num_attention_heads":40,"head_dim":256,"num_key_value_heads":4})";
  auto wide = load(1);
  REQUIRE(wide.storage_identity() != p.storage_identity());
  REQUIRE(wide.storage_identity() == load(2).storage_identity());
  std::ofstream(model)
      << R"({"text_config":{"num_hidden_layers":16,"num_attention_heads":8,"hidden_size":768,"kv_lora_rank":null,"head_dim":null}})";
  auto mha = load(2);
  REQUIRE(mha.kv_heads == 8 && mha.head_dim == 96 &&
          mha.block_bytes == 6 * MiB);
  wide.validate_view(false, 48, 4, 2048, 0);
  reject([&] { wide.validate_view(false, 48, 8, 2048, 0); });
  reject([&] { wide.validate_view(false, 24, 4, 4096, 4096); });
  std::ofstream(model)
      << R"({"num_hidden_layers":16,"num_attention_heads":8,"head_dim":128,"num_key_value_heads":1})";
  auto mqa = load(2);
  REQUIRE(mqa.replicas() == 2 && mqa.row_bytes() == 256);
  REQUIRE(mqa.disk_bytes() == load(1).disk_bytes());
  std::ofstream(model)
      << R"({"num_hidden_layers":16,"num_attention_heads":24,"head_dim":128,"num_key_value_heads":4})";
  auto replicas = load(8);
  REQUIRE(replicas.shards() == 4 && replicas.writer_mask() == 0x55);
  REQUIRE(replicas.storage_identity() == load(4).storage_identity());
  REQUIRE(replicas.private_for(2) && !replicas.private_for(3));
  REQUIRE(replicas.staging.shared_bytes + 4 * replicas.private_for(0) <=
          replicas.staging.total);
  replicas.validate_view(false, 16, 1, 256, 256);
  std::ofstream(model)
      << R"({"num_hidden_layers":16,"num_attention_heads":24,"head_dim":128,"num_key_value_heads":3})";
  reject([&] { load(8); });
  std::ofstream(model) << R"({"text_config":{"num_hidden_layers":27,"kv_lora_rank":512,"qk_rope_head_dim":64}})";
  REQUIRE(load(1, R"(,"capacity_gib":512)").capacity == 69042);
  REQUIRE(load(2, R"(,"capacity_gib":512)").capacity == 69042);
  REQUIRE(load(2).block_bytes == 7962624);
  auto mla = load(1);
  REQUIRE(mla.staging.total == (20ull << 30));
  REQUIRE(mla.single_mla() && mla.tagged(1) == 1);
  for (unsigned tp : {2u, 4u, 8u}) {
    auto multi = load(tp);
    REQUIRE(multi.staging.total == (20ull << 30) * tp);
    REQUIRE(multi.single_mla() && multi.replicated() && multi.shards() == 1);
    REQUIRE(multi.disk_bytes() == mla.disk_bytes() &&
            multi.staging.read_windows > 0);
    REQUIRE(multi.storage_identity() == mla.storage_identity());
    REQUIRE(multi.tagged(1) == mla.tagged(1));
    REQUIRE(load(tp, R"(,"capacity_gib":512)").capacity == 69042);
    for (unsigned rank = 1; rank < tp; ++rank) REQUIRE(multi.private_for(rank) == 0);
  }
  for (unsigned tp : {3u, 5u, 6u, 7u, 16u}) reject([&] { load(tp); });
  // Open the same MLA snapshot at a different TP in both directions.
  for (unsigned tp : {4u, 8u, 2u, 1u}) {
    auto session = load(tp);
    session.storage_path = (tmp.path / "restart").string();
    auto device = open_snapshot_device(session, "restart-" + std::to_string(getpid()));
    Snapshot snapshot(*device, session.capacity, session.storage_identity());
    auto rows = snapshot.load();
    if (tp == 4) {
      REQUIRE(rows.empty());
      snapshot.save({{0, 1, "prefix", session.tagged(1)}});
    } else {
      REQUIRE(rows.size() == 1 && rows[0].key == "prefix" && rows[0].extent == 1);
    }
  }
  std::ofstream(model)
      << R"({"num_hidden_layers":27,"kv_lora_rank":448,"qk_rope_head_dim":128})";
  auto split = load(2);
  REQUIRE(split.block_bytes == mla.block_bytes);
  REQUIRE(split.storage_identity() != mla.storage_identity());
  split.validate_view(true, 27, 0, 1152, 0);
  split.validate_view(true, 27, 1, 896, 256);
  reject([&] { split.validate_view(true, 27, 1, 1024, 128); });
  fs::create_directory(dir);
  std::ofstream(dir / "data.bin") << "untouched";
  reject([&] { open_snapshot_device(mla, "unmarked"); });
  REQUIRE(!fs::exists(dir / "layout") && !fs::exists(dir / "metadata"));
  REQUIRE(fs::file_size(dir / "data.bin") == 9);
}
int main(int argc, char** argv) try {
  if (argc == 2 && !std::strcmp(argv[1], "--stall")) {
    shared_pages(true);
    return 0;
  }
  REQUIRE(argc == 1);
  descriptor_limit();
  layouts();
  shared_pages();
  for (unsigned tp : {2u, 4u, 8u}) shared_mla(tp);
  staging_budget();
  run(48 * MiB, MiB, 21);
  run(48 * MiB, 2 * MiB, 21, 4);
  run(7776 * 1024, MiB, 135, 0, false);
  run(7776 * 1024, MiB / 2, 135, 2);
  run(48 * MiB, MiB / 2, 21, .25);
} catch (const std::exception& e) {
  std::fprintf(stderr, "uring test: %s\n", e.what());
  return 1;
}
