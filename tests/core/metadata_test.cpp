// SPDX-License-Identifier: Apache-2.0
#include "model_fixture.h"
#include "index.h"
#include "wire.h"
#include <future>
#include "ckv/flight.h"
#include "ckv/profile.h"
#include "ckv/staging.h"
#include "storage/calibration.h"
#include <sys/wait.h>
#include <signal.h>
#include <unistd.h>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <filesystem>
#include <thread>
#include <chrono>

using namespace cascadekv;
using namespace ckv;
using namespace std::chrono_literals;
#define REQUIRE(x)                          \
  do {                                      \
    if (!(x)) throw std::runtime_error(#x); \
  } while (false)
namespace {
template <class Fn>
void reject(Fn fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("invalid operation accepted");
}
struct Server {
  pid_t pid = -1;
  void stop(int sig) {
    REQUIRE(pid > 0 && !kill(pid, sig));
    int status;
    REQUIRE(waitpid(pid, &status, 0) == pid);
    pid = -1;
    if (sig == SIGKILL)
      REQUIRE(WIFSIGNALED(status) && WTERMSIG(status) == sig);
    else
      REQUIRE(WIFEXITED(status) && !WEXITSTATUS(status));
  }
  ~Server() {
    if (pid > 0) {
      kill(pid, SIGTERM);
      waitpid(pid, nullptr, 0);
    }
  }
};
// Exercise the actual RPC timeout and make sure no cleanup packet or later
// request can consume a delayed response on the same connection.
void rpc_failures(const std::string& path, const std::string& cfg) {
  auto endpoint = path + "/rpc.sock";
  auto addr = address(endpoint);
  int listener = socket(AF_UNIX, SOCK_SEQPACKET, 0);
  REQUIRE(listener >= 0);
  REQUIRE(!bind(listener, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)));
  for (bool stall : {false, true}) {
    auto peer = std::async(std::launch::async, [=] {
      if (!stall) {
        // The path already exists while the service finishes startup.
        std::this_thread::sleep_for(10ms);
        REQUIRE(!listen(listener, 1));
      }
      int fd = accept(listener, nullptr, nullptr);
      REQUIRE(fd >= 0);
      auto respond = [&](char op, const std::string& reply) {
        char method;
        REQUIRE(recv(fd, &method, 1, 0) == 1 && method == op);
        if (!reply.empty())
          REQUIRE(send(fd, reply.data(), reply.size(), MSG_NOSIGNAL) ==
                  ssize_t(reply.size()));
      };
      auto ok = std::string(1, 0);
      respond(Join, ok + encode({Ticket{7}}));
      respond(Evictions, "\1rejected");
      respond(Evictions, ok + encode({Ticket{9}}));
      respond(Lookup, ok + encode(std::vector<Ticket>(max_keys)));
      // The second batch contains one key. Two tickets are a protocol error.
      respond(Lookup, stall ? "" : ok + encode(std::vector<Ticket>(2)));
      char next;
      REQUIRE(recv(fd, &next, 1, 0) == 0);
      close(fd);
    });
    Metadata client(endpoint, cfg, "engine", "model", -1, 2, 1);
    reject([&] { client.evictions(); });
    REQUIRE(client.evictions() == 9);
    try {
      client.acquire(std::vector<std::string>(max_keys + 1, "key"));
      REQUIRE(false);
    } catch (const std::runtime_error& e) {
      REQUIRE(std::string(e.what()) == (stall ? "metadata response timed out"
                                             : "invalid metadata response"));
    }
    reject([&] { client.evictions(); });
    peer.get();
  }
  close(listener);
}
void exercise(const char* exe, const std::string& path, bool replicated,
              int capacity = 1) {
  TestModel model;
  auto cfg = path + "/io.json", socket = path + "/meta", a = path + "/a",
       b = path + "/b";
  std::ofstream(cfg)
      << R"({"allow_raw_nvme":true,"pool_name":"test","snapshot_core":2,"devices":["ffff:ff:1f.7"],"cores":[0,1],"ranks":2,"capacity":)"
      << capacity << R"(,"offset_mib":1,"shm_id":)" << getpid()
      << R"(,"read_priority":true,"model_config":)"
      << (replicated ? model.mla(27, 512, 64) : model.gqa(16, 8, 128)) << "}";
  if (!replicated && capacity == 1) rpc_failures(path, cfg);
  Server server{fork()};
  if (!server.pid) {
    execl(exe, exe, cfg.c_str(), socket.c_str(), nullptr);
    _exit(1);
  }
  REQUIRE(server.pid > 0);
  for (int i = 0; i < 500 && access(socket.c_str(), F_OK); ++i)
    std::this_thread::sleep_for(2ms);
  if (capacity > 1) {
    Metadata scheduler(socket, cfg, a, "model", -1, 2, capacity);
    Metadata rank(socket, cfg, a, "model", 0, 2, capacity);
    std::vector<std::string> keys;
    for (int i = 0; i < 129; ++i) keys.push_back(std::to_string(i));
    auto writes = scheduler.reserve(keys);
    REQUIRE(writes.at(127).stage && !writes.at(128).stage);
    REQUIRE(scheduler.acquire({keys.back()}).empty());
    for (auto t : writes) rank.commit(t);
    auto hits = scheduler.acquire(keys);
    REQUIRE(hits.size() == 129 && hits[127].flight && !hits[128].flight);
    scheduler.cancel({hits[0]});
    // A private read already in progress stays private until its last lease ends.
    auto more = scheduler.acquire({keys.back()});
    REQUIRE(!more.at(0).flight);
    scheduler.cancel(more);
    scheduler.cancel(hits);
    REQUIRE(scheduler.acquire({keys.back()}).at(0).flight);
    // Refill the 128 shared slots. Committed copies are reusable until
    // pressure arrives. Even one outstanding reader prevents reuse.
    std::vector<Ticket> cached;
    for (int i = 0; i < 128; ++i) {
      auto t = scheduler.reserve({"c" + std::to_string(i)}).at(0);
      REQUIRE(t.stage);
      rank.publish(t.stage, t.generation);
      rank.commit(t);
      rank.commit(t);
      cached.push_back(t);
    }
    auto pin = scheduler.acquire({"c0"});
    REQUIRE(pin.at(0).stage == cached[0].stage);
    auto next = scheduler.reserve({"new"}).at(0);
    REQUIRE(next.stage == cached[1].stage);
    REQUIRE(scheduler.acquire({"new"}).empty());
    auto older = scheduler.acquire({"c1"});
    REQUIRE(!older.at(0).stage && older[0].generation == cached[1].generation);
    scheduler.cancel(older);
    scheduler.cancel(pin);
    REQUIRE(scheduler.acquire({"c0"}).at(0).stage == cached[0].stage);
    return;
  }
  Index writer(a, 1, 2, 256, false, cfg, socket, "model");
  Index reader(b, 1, 2, 256, true, cfg, socket, "model");
  auto connect = [&](std::string id, int rank) {
    return Metadata(socket, cfg, id, "model", rank, 2, 1);
  };
  auto w0 = connect(a, 0), w1 = connect(a, 1), r0 = connect(b, 0),
       r1 = connect(b, 1);
  REQUIRE(w0.pool() == r0.pool());
  if (replicated) {
    // Ranks sharing an MLA window must agree on chunk boundaries.
    auto dir = path + "/smaller-chunks";
    std::filesystem::create_directory(dir);
    auto other = dir + "/io.json";
    std::filesystem::copy_file(cfg, other);
    std::ofstream(dir + "/calibration.json")
        << R"({"ssd_gib_s":8,"h2d_gib_s":16,"control_us":0.25,)"
        << R"("dseq_kib":128,"dseq_max_kib":128,"ssd_count":1,"stripe_kib":128})";
    REQUIRE(Profile::load(other.c_str()).chunk_bytes() !=
            Profile::load(cfg.c_str()).chunk_bytes());
    reject([&] { Metadata mixed(socket, other, "mixed", "model", 0, 2, 1); });
  }
  REQUIRE(access(a.c_str(), F_OK) != 0 && access(b.c_str(), F_OK) != 0);
  reject([&] { connect(a, 0); });
  reject([&] { Metadata bad(socket, cfg, b, "different", 0, 2, 1); });
  auto write = [&](std::string key) {
    REQUIRE(writer.lookup("w", {key}, 256, 0) == 0);
    writer.advance("w", {0}, 0, 256);
    writer.drop("w");
    return writer.finish_step().writes;
  };
  auto key = std::string("x\0x", 3);
  auto op = write(key).at(0);
  auto a0 = w0.extent(op.slot, op.version), a1 = w1.extent(op.slot, op.version);
  REQUIRE(a0 && a0 == a1 && KVLayout::writer_tp(a0) == (replicated ? 0u : 2u));
  REQUIRE(r0.extent(op.slot, op.version) == a0 &&
          r1.extent(op.slot, op.version) == a1);
  Ticket t{op.version, 0, op.slot};
  REQUIRE(write(key).empty());
  REQUIRE(reader.lookup("hit", {key}, 257, 0) == 0);
  reject([&] { r0.commit(t); });
  w0.commit(t);
  if (!replicated) {
    REQUIRE(reader.lookup("hit", {key}, 257, 0) == 0);
    REQUIRE(write("second").empty());
    w1.commit(t);
  } else
    reject([&] { w1.commit(t); });
  REQUIRE(reader.lookup("cancel", {key}, 257, 0) == 256);
  reader.drop("cancel");
  REQUIRE(reader.lookup("hit", {key, "missing"}, 513, 0) == 256);
  reader.allocate("hit", {4}, 256);
  auto read = reader.finish_step().reads.at(0);
  reader.drop("hit");
  REQUIRE(read.lease && read.version == op.version && read.slot == op.slot);
  REQUIRE(bool(read.flight) == replicated);
  REQUIRE(writer.lookup("same", {key}, 257, 0) == 256);
  writer.allocate("same", {9}, 256);
  auto same = writer.finish_step().reads.at(0);
  REQUIRE(read.flight == same.flight && read.lease != same.lease);
  Ticket other{same.version, same.lease, same.slot};
  Ticket lease{read.version, read.lease, read.slot};
  reject([&] { w0.release({lease}); });
  REQUIRE(write("second").empty());
  r0.release({lease});
  REQUIRE(write("second").empty());
  r1.release({lease});
  REQUIRE(write("second").empty());
  w0.release({other});
  REQUIRE(write("second").empty());
  w1.release({other});
  REQUIRE(reader.lookup("new", {key}, 257, 0) == 256);
  reader.allocate("new", {5}, 256);
  auto again = reader.finish_step().reads.at(0);
  if (replicated) REQUIRE(again.flight > read.flight);
  Ticket last{again.version, again.lease, again.slot};
  // The sole SSD slot becomes reusable after both SSD completions.
  // Repeated completion from the same rank cannot drop a peer's pin.
  r0.read_done({last, last});
  r0.flush();
  REQUIRE(write("second").empty());
  r1.read_done({last});
  r1.flush();
  auto recycled = write("second").at(0);
  REQUIRE(recycled.slot == op.slot && recycled.version > op.version);
  reject([&] { r1.extent(op.slot, op.version); });
  REQUIRE(w0.extent(recycled.slot, recycled.version) == a1);
  REQUIRE(w1.extent(recycled.slot, recycled.version) == a0);
  reject([&] { w0.commit(t); });
  REQUIRE(reader.lookup("old", {key}, 257, 0) == 0);
  // Delayed H2D releases (MLA) must not change the new generation.
  r0.buffer_done({last});
  r1.buffer_done({last});
  r0.flush();
  r1.flush();
  REQUIRE(recycled.stage && recycled.stage == op.stage);
  REQUIRE(reader.lookup("early", {"second"}, 257, 0) == 0);
  w0.publish(recycled.stage, recycled.version);
  if (!replicated) {
    REQUIRE(reader.lookup("early", {"second"}, 257, 0) == 0);
    w1.publish(recycled.stage, recycled.version);
  }
  // An unallocated lookup may be cancelled before the SSD write.
  REQUIRE(reader.lookup("cancel2", {"second"}, 257, 0) == 256);
  reader.drop("cancel2");
  REQUIRE(reader.lookup("early", {"second"}, 257, 0) == 256);
  reader.allocate("early", {1}, 256);
  auto hit = reader.finish_step().reads.at(0);
  REQUIRE(hit.stage == recycled.stage && hit.lease && !hit.flight);
  Ticket pending{hit.version, hit.lease, hit.slot};
  Ticket saved{hit.version, 0, hit.slot, uint32_t(hit.stage)};
  w0.commit(saved);
  if (!replicated) w1.commit(saved);
  r1.release({pending});
  r0.release({pending});
  REQUIRE(reader.lookup("retained", {"second"}, 257, 0) == 256);
  reader.allocate("retained", {1}, 256);
  auto retained = reader.finish_step().reads.at(0);
  REQUIRE(retained.stage == hit.stage);
  Ticket active{retained.version, retained.lease, retained.slot};
  auto foreign = connect("foreign", 0);
  foreign.buffer_done({active});
  reject(
      [&] { foreign.flush(); });  // a foreign engine cannot release this buffer
  // A scheduler step can release more than two packets. A distinct lease
  // in the short tail must retire too, or the slot cannot be reused below.
  REQUIRE(reader.lookup("tail", {"second"}, 257, 0) == 256);
  reader.allocate("tail", {2}, 256);
  auto extra = reader.finish_step().reads.at(0);
  Ticket tail{extra.version, extra.lease, extra.slot};
  std::vector<Ticket> completed(2048, active);
  completed.push_back(tail);
  r0.buffer_done(completed);
  r0.flush();
  // SSD eviction may detach the old generation while rank 1 still uses
  // its host slot. The replacement must use a private buffer until then.
  auto detached = write("detached").at(0);
  REQUIRE(!detached.stage && detached.version > retained.version);
  r1.buffer_done({active, tail});
  r1.flush();
  Ticket replacement{detached.version, 0, detached.slot};
  w0.commit(replacement);
  if (!replicated) w1.commit(replacement);
  auto third = write("third").at(0);
  REQUIRE(third.stage == hit.stage);
  // Old atomics must not expose a new generation in the same host slot.
  REQUIRE(reader.lookup("stale", {"third"}, 257, 0) == 0);
  w0.publish(third.stage, third.version);
  if (!replicated) w1.publish(third.stage, third.version);
  REQUIRE(reader.lookup("stale", {"third"}, 257, 0) == 256);
  reader.drop("stale");
  REQUIRE(write("fourth").empty());
  saved = {third.version, 0, third.slot};
  w0.commit(saved);
  if (!replicated) w1.commit(saved);
  REQUIRE(reader.lookup("disk", {"third"}, 257, 0) == 256);
  reader.allocate("disk", {7}, 256);
  REQUIRE(!reader.finish_step().reads.at(0).stage);
}
// Real metadata RPC and SPDK snapshot codec over a private test image.
void portable(const char* exe, const std::string& path, unsigned heads) {
  const bool mla = !heads;
  auto cfg = path + "/kv" + std::to_string(heads) + ".json";
  auto model = cfg + ".model";
  std::ofstream(model)
      << (mla ? R"({"text_config":{"num_hidden_layers":27,"kv_lora_rank":512,"qk_rope_head_dim":64}})"
              : R"({"num_hidden_layers":48,"num_attention_heads":40,"hidden_size":5120,"num_key_value_heads":)" +
                    std::to_string(heads) + "}");
  std::string identity;
  std::vector<std::string> keys;
  std::vector<unsigned> writers;
  for (unsigned tp : {1, 2, 4, 8, 2, 1}) {
    auto socket = cfg + std::to_string(keys.size());
    {
      std::ofstream f(cfg);
      f << R"({"devices":["ffff:ff:1f.7"],"allow_raw_nvme":true,"pool_name":"test","snapshot_core":9,)"
        << R"("offset_mib":1,"shm_id":1,"read_priority":false,"capacity":8,)"
        << R"("model_config":")" << model << R"(","staging_gib":1,"ranks":)" << tp
        << R"(,"cores":[0)";
      for (unsigned i=1; i<tp; ++i) f << "," << i;
      f << "]}";
    }
    auto p = Profile::load(cfg.c_str());
    REQUIRE(p.single_mla() == mla);
    REQUIRE(p.disk_bytes() == (mla ? 7962624u : (6u * heads) << 20));
    if (identity.empty()) identity = p.storage_identity();
    REQUIRE(identity == p.storage_identity());
    Server server{fork()};
    if (!server.pid) {
      if (setenv("CKV_TEST_MEDIA", (cfg + ".image").c_str(), 1)) _exit(1);
      execl(exe, exe, cfg.c_str(), socket.c_str(), nullptr);
      _exit(1);
    }
    REQUIRE(server.pid > 0);
    for (int i = 0; i < 500 && access(socket.c_str(), F_OK); ++i)
      std::this_thread::sleep_for(2ms);
    Metadata scheduler(socket, cfg, "engine", "portable", -1, tp, 8);
    std::vector<std::unique_ptr<Metadata>> ranks;
    for (unsigned i=0; i<tp; ++i)
      ranks.emplace_back(new Metadata(socket, cfg, "engine", "portable", i, tp, 8));
    auto splits = std::count_if(writers.begin(), writers.end(),
                                [tp](unsigned writer) { return writer < tp; });
    auto expected = p.staging.split_plan(p, p.replicated() ? 0 : splits);
    for (const auto& rank : ranks) {
      const auto& plan = rank->plan();
      REQUIRE(plan.kv.ranks == tp && plan.kv.format == p.format);
      REQUIRE(plan.private_bytes == expected.private_bytes);
    }
    if (!keys.empty()) {
      auto hits = scheduler.acquire(keys);
      REQUIRE(hits.size() == keys.size());
      for (size_t i=0; i<keys.size(); ++i) {
        auto t = hits[i];
        REQUIRE(bool(t.flight) == (mla ? tp > 1 : writers[i] < tp));
        for (auto& rank : ranks)
          REQUIRE(KVLayout::writer_tp(rank->extent(t.slot, t.generation)) ==
                  (mla ? 0 : writers[i]));
      }
      scheduler.cancel(hits);
    }
    keys.push_back("key" + std::to_string(keys.size()));
    writers.push_back(p.shards());
    auto w = scheduler.reserve({keys.back()}).at(0);
    for (unsigned i = 0; i < tp; ++i) {
      if (!p.writes(i)) continue;
      REQUIRE(scheduler.acquire({keys.back()}).empty());
      if (p.pages() && p.replicated()) ranks[i]->publish(w.stage, w.generation);
      ranks[i]->commit(w);
    }
    auto hit = scheduler.acquire({keys.back()});
    REQUIRE(hit.size() == 1);
    scheduler.cancel(hit);
    server.stop(SIGTERM);
  }
}

void recovery(const char* exe, const std::string& path) {
  TestModel model;
  auto cfg = path + "/persistent.json";
  auto key = std::string("a\0b", 3);
  for (int pass = 0; pass < 3; ++pass) {
    std::ofstream(cfg)
        << R"({"allow_raw_nvme":true,"pool_name":"test","snapshot_core":2,"devices":["ffff:ff:1f.7"],"cores":[0,1],"ranks":2,"capacity":8,"offset_mib":1,"shm_id":)"
        << getpid() + pass << R"(,"model_config":)" << model.gqa(8, 2, 128)
        << R"(,"read_priority":)" << (pass ? "false" : "true") << R"(})";
    auto socket = path + "/restart" + std::to_string(pass);
    Server server{fork()};
    if (!server.pid) {
      if (setenv("CKV_TEST_MEDIA", (cfg + ".image").c_str(), 1)) _exit(1);
      execl(exe, exe, cfg.c_str(), socket.c_str(), nullptr);
      _exit(1);
    }
    REQUIRE(server.pid > 0);
    for (int i = 0; i < 500 && access(socket.c_str(), F_OK); ++i)
      std::this_thread::sleep_for(2ms);
    if (pass)
      reject([&] { Metadata bad(socket, cfg, "e", "wrong-model", -1, 2, 8); });
    Metadata m(socket, cfg, "e", "model", -1, 2, 8),
        r0(socket, cfg, "e", "model", 0, 2, 8),
        r1(socket, cfg, "e", "model", 1, 2, 8);
    if (!pass) {
      auto batch = m.reserve({key, "partial"});
      r0.commit(batch.at(0));
      r1.commit(batch.at(0));
      r0.commit(batch.at(1));
      REQUIRE(m.acquire({key}).size() == 1);
    } else if (pass == 1) {
      REQUIRE(m.acquire({key, "partial"}).size() == 1);
      REQUIRE(m.acquire({"partial"}).empty());
      // The first block stays pinned. Only the oldest unpinned block
      // may be reused. Stop with its replacement half written.
      for (auto t : m.reserve({"b", "c", "d", "e", "f", "g", "h"})) {
        r0.commit(t);
        r1.commit(t);
      }
      Ticket t;
      for (int i = 0; i < 500 && !t.generation; ++i) {
        t = m.reserve({"new"}).at(0);
        if (!t.generation) std::this_thread::sleep_for(2ms);
      }
      REQUIRE(t.generation && t.slot == 1);
      r0.commit(t);
    } else {
      REQUIRE(m.acquire({key}).size() == 1);
      REQUIRE(m.acquire({"b"}).empty());
      REQUIRE(m.acquire({"new"}).empty());
      REQUIRE(m.acquire({"h"}).size() == 1);
      break;
    }
    server.stop(SIGTERM);
  }
}
void snapshot_recovery(const char* exe, const std::string& path) {
  TestModel model;
  auto cfg = path + "/snap.json";
  for (int pass = 0; pass < 5; ++pass) {
    // Use a short timer to test periodic capture and delayed slot reuse.
    // For other boots, only a clean shutdown can produce a checkpoint.
    std::ofstream out(cfg);
    out << R"({"allow_raw_nvme":true,"pool_name":"test","snapshot_core":2,"devices":["ffff:ff:1f.7"],"cores":[0,1],"ranks":2,"capacity":8,"offset_mib":1,"shm_id":)"
        << getpid() << R"(,"model_config":)" << model.gqa(8, 2, 128)
        << R"(,"read_priority":true)";
    if (pass != 4)
      out << R"(,"snapshot_interval_ms":)"
          << (pass == 0 || pass == 3 ? 50 : 60000);
    out << "}";
    out.close();
    if (pass == 4)
      REQUIRE(Profile::load(cfg.c_str()).snapshot_interval_ms == 5000);
    auto socket = path + "/snap" + std::to_string(pass);
    auto log = socket + ".log";
    Server server{fork()};
    if (!server.pid) {
      if (setenv("CKV_TEST_MEDIA", (cfg + ".image").c_str(), 1)) _exit(1);
      if (!std::freopen(log.c_str(), "w", stderr)) _exit(1);
      execl(exe, exe, cfg.c_str(), socket.c_str(), nullptr);
      _exit(1);
    }
    REQUIRE(server.pid > 0);
    for (int i = 0; i < 500 && access(socket.c_str(), F_OK); ++i)
      std::this_thread::sleep_for(2ms);
    Metadata m(socket, cfg, "e", "model", -1, 2, 8),
        a(socket, cfg, "e", "model", 0, 2, 8),
        b(socket, cfg, "e", "model", 1, 2, 8);
    auto save = [&](const std::string& key) {
      auto t = m.reserve({key}).at(0);
      REQUIRE(t.generation);
      a.commit(t);
      b.commit(t);
    };
    if (pass == 0) {
      save("a");
      auto partial = m.reserve({"partial"}).at(0);
      a.publish(partial.stage, partial.generation);
      b.publish(partial.stage, partial.generation);
      a.commit(partial);
      auto memory = m.acquire({"partial"});
      REQUIRE(memory.at(0).stage == partial.stage);
      m.cancel(memory);
      bool saved = false;
      for (int i = 0; i < 500 && !saved; ++i) {
        std::ifstream f(log);
        for (std::string line; std::getline(f, line);)
          if (line.find("snapshot blocks=1 ") != std::string::npos)
            saved = true;
        if (!saved) std::this_thread::sleep_for(2ms);
      }
      REQUIRE(saved);
    } else {
      REQUIRE(m.acquire({"a"}).size() == 1);
      REQUIRE(m.acquire({"partial"}).empty());
      if (pass == 1) {
        save("not-snapshotted");
        REQUIRE(m.acquire({"not-snapshotted"}).size() == 1);
      } else if (pass == 2) {
        REQUIRE(m.acquire({"not-snapshotted"}).empty());
        for (auto key : {"b", "c", "d", "e", "f", "g"}) save(key);
      } else if (pass == 3) {
        // Keep a and c..g pinned across both replacements. Otherwise the
        // recycler may legitimately evict c as soon as "new" is reserved.
        REQUIRE(m.acquire({"c", "d", "e", "f", "g"}).size() == 5);
        save("h");
        Ticket t;
        for (int i = 0; i < 500 && !t.generation; ++i) {
          t = m.reserve({"new"}).at(0);
          if (!t.generation) std::this_thread::sleep_for(2ms);
        }
        REQUIRE(t.generation && t.slot == 1);
        a.commit(t);
      } else {
        REQUIRE(m.acquire({"b"}).empty());
        REQUIRE(m.acquire({"new"}).empty());
        REQUIRE(m.acquire({"c", "d", "e", "f", "g"}).size() == 5);
      }
    }
    server.stop(pass == 2 || pass == 4 ? SIGTERM : SIGKILL);
  }
}
void shared_window_exhaustion() {
  using Sharing = KVLayout::Sharing;
  ReadWindows windows;
  windows.init(ReadMode::FixedOrPrivate, 1);
  uint64_t shared = 0, fallback = 0, split = 0;
  REQUIRE(windows.acquire(shared, 1, false, Sharing::Replica) && shared);
  REQUIRE(windows.acquire(shared, 2, true, Sharing::Replica));
  REQUIRE(windows.acquire(fallback, 3, false, Sharing::Replica) && !fallback);
  REQUIRE(!windows.release(shared));
  REQUIRE(!windows.acquire(split, 4, false, Sharing::Split));
  REQUIRE(windows.release(shared));
  REQUIRE(windows.acquire(fallback, 5, true, Sharing::Replica) && !fallback);
  REQUIRE(windows.acquire(split, 6, false, Sharing::Split) && split != shared);
  REQUIRE(windows.release(split));
}
}  // namespace
int main(int argc, char** argv) try {
  shared_window_exhaustion();
  REQUIRE(argc == 2);
  ReadFence fence{};
  auto first = flight_id(1, 0), next = flight_id(2, 0);
  REQUIRE(fence.claim(first));
  REQUIRE(!fence.claim(first) && fence.result(first) == -EAGAIN);
  fence.finish(first, 0);
  REQUIRE(!fence.claim(first) && !fence.result(first));
  REQUIRE(fence.claim(next));
  REQUIRE(!fence.claim(first) && fence.result(first) == -ESTALE);
  fence.finish(next, -EIO);
  REQUIRE(fence.result(next) == -EIO);
  auto x = locate(4 * stripe - 4096, 8192, 4);
  REQUIRE(x.device == 3 && x.length == 4096 && x.offset == stripe - 4096);
  x = locate(4 * stripe, 4096, 4);
  REQUIRE(x.device == 0 && x.offset == stripe);
  Profile layout{};
  layout.ranks = 2;
  layout.block_bytes = 24ull << 20;
  layout.capacity = 8;
  auto unaligned = locate(7776 * 1024, stripe, 4);
  REQUIRE(unaligned.device == 0 && unaligned.offset == 2016 * 1024 &&
          unaligned.length == 32 * 1024);
  REQUIRE(layout.extent_count() == 8);
  auto pattern =
      (std::filesystem::temp_directory_path() / "ckv-test-XXXXXX").string();
  REQUIRE(mkdtemp(pattern.data()));
  for (bool replica : {false, true}) exercise(argv[1], pattern, replica);
  REQUIRE(window_count(100, 24u << 20) == 42);
  exercise(argv[1], pattern, true, 160);
  for (unsigned heads : {8u, 4u, 0u}) portable(argv[1], pattern, heads);
  recovery(argv[1], pattern);
  snapshot_recovery(argv[1], pattern);
  auto profile = pattern + "/depth.json";
  TestModel fixture;
  auto load = [&](std::string value, const char* device = "ffff:ff:1f.7") {
    std::ofstream(profile)
        << R"({"allow_raw_nvme":true,"pool_name":"test","snapshot_core":2,"devices":[")" << device
        << R"("],"cores":[0],"ranks":1,"capacity":1,"offset_mib":1,"shm_id":1,"model_config":)"
        << fixture.mla(27, 512, 64) << R"(,"read_priority":true)"
        << (value.empty() ? "" : R"(,"read_qd":)" + value) << "}";
    return Profile::load(profile.c_str());
  };
  REQUIRE(load("").read_qd == 4);
  // The SPDK budget covers the group. Changing it only affects live joins.
  const auto shape_path = fixture.path;
  auto staged = [&](uint32_t ranks, const std::string& extra = "") {
    std::ofstream(profile)
        << R"({"allow_raw_nvme":true,"pool_name":"test","snapshot_core":2,"devices":["ffff:ff:1f.7"],"cores":[0)"
        << (ranks == 2 ? ",1" : "") << R"(],"ranks":)" << ranks
        << R"(,"capacity":4096,"offset_mib":1,"shm_id":1,"read_priority":true,"model_config":)"
        << shape_path << extra << "}";
    return Profile::load(profile.c_str());
  };
  constexpr uint64_t mib = 1ull << 20;
  fixture.gqa(48, 8, 128);
  auto q1 = staged(1, R"(,"staging_gib":50)");
  auto q2 = staged(2, R"(,"staging_gib":50)");
  REQUIRE(q1.write_bytes() == 1008 * mib &&
          q2.write_bytes() == q1.write_bytes());
  REQUIRE(q2.private_for(0) == 1045 * 24 * mib &&
          q2.private_for(0) == q2.private_for(1));
  REQUIRE(q1.private_for(0) + q1.write_bytes() <= q1.staging.total);
  REQUIRE(q2.private_for(0) * 2 + q2.staging.shared_bytes <= q2.staging.total);
  REQUIRE(q1.storage_identity() == q2.storage_identity());
  // Identical sizes do not imply the same KV head layout.
  std::ofstream(shape_path)
      << R"({"num_hidden_layers":32,"num_attention_heads":24,"num_key_value_heads":8,"head_dim":96})";
  auto gqa = staged(1);
  auto two = staged(2);
  REQUIRE(gqa.pages() && gqa.storage_identity() == two.storage_identity());
  REQUIRE(two.valid_writer(8));
  two.validate_view(false, 32, 4, 768, 768);
  std::ofstream(shape_path)
      << R"({"num_hidden_layers":32,"num_attention_heads":24,"num_key_value_heads":4,"head_dim":192})";
  auto wide = staged(2);
  REQUIRE(!wide.valid_writer(8) &&
          wide.storage_identity() != two.storage_identity());
  std::ofstream(shape_path)
      << R"({"num_hidden_layers":32,"kv_lora_rank":448,"qk_rope_head_dim":64})";
  auto mla = staged(2);
  REQUIRE(mla.replicated());
  REQUIRE(mla.storage_identity() == staged(1).storage_identity());
  mla.validate_view(true, 32, 1, 896, 128);
  fixture.mla(27, 512, 64);
  auto replica = staged(2, R"(,"staging_gib":50)");
  auto pages = [](uint64_t n) {
    return (n + 2 * mib - 1) / (2 * mib) * (2 * mib);
  };
  auto windows = window_count(replica.capacity, replica.block_bytes);
  auto fences = replica.block_bytes / 4096 * sizeof(ReadFence);
  REQUIRE(pages(replica.private_for(0)) * 2 + pages(replica.write_bytes()) +
              pages(windows * (replica.block_bytes + fences)) <=
          replica.staging.total);
  auto tiny = staged(2, R"(,"staging_gib":1)");
  REQUIRE(tiny.staging.read_windows && tiny.staging.read_windows < windows);
  REQUIRE(tiny.staging.shared_bytes + 2 * pages(tiny.private_for(0)) <=
          tiny.staging.total);
  for (auto bad : {"0000:aa:20.0", "0000:aa:00.8", "0000:AA:00.0",
                   "0000:00:0.0", "0000:aa-00.0", "0000:aa:00.0x"})
    reject([&] { load("", bad); });
  REQUIRE(load("1").read_qd == 1);
  REQUIRE(load("256").read_qd == 256);
  for (auto bad : {"0", "-1", "257", "true", "null", "1.5", R"("4")"})
    reject([&] { load(bad); });
  // Include the boundary but do not bridge a dip between passing samples.
  auto window = sequential_window({19, 20, 18, 19.8}, 0.95);
  REQUIRE(window.first == 0 && window.last == 1 && window.peak == 20);
  // Replay the two-drive calibration from io_uring-backend (8a0cf00).
  ChunkSizingInputs inputs{19.59, 23.156, 11.102, 256, 2, 128, 512};
  auto choice = select_chunk_size(48u << 20, inputs);
  REQUIRE(choice.optimum > 3u << 20 && choice.bytes == 1u << 20);
  REQUIRE(select_chunk_size(256u << 10, inputs).bytes == 256u << 10);
  inputs.dseq_max_kib = 384;
  reject([&] { select_chunk_size(48u << 20, inputs); });
  Profile p{};
  p.block_bytes = 24u << 20;
  p.sizing = {8, 24, 10, 1024, 4, 128};
  for (unsigned qd = 1; qd <= 256; ++qd) {
    p.read_qd = qd;
    auto limit = calibration::transfer_limit(p.block_bytes, p.read_qd);
    REQUIRE(limit % 4096 == 0 && limit >= (1u << 20));
    REQUIRE(limit * qd <= (256u << 20));
    if (qd <= 32) REQUIRE(limit == (8u << 20));
    REQUIRE(p.chunk_bytes() == 4u << 20);
  }
  p.read_qd = 4;
  p.sizing.control_us = 80;
  REQUIRE(p.chunk_bytes() == 8u << 20);
  p.sizing.ssd_count = 1;
  p.block_bytes = 48u << 20;
  p.sizing.control_us = 0.5;
  REQUIRE(p.chunk_bytes() == 1u << 20);  // Target exactly at the 1 MiB floor.
  p.sizing.control_us = 1;  // D* is about 1.09 MiB, closer to 1 MiB than 2 MiB.
  REQUIRE(p.chunk_bytes() == 2u << 20);
  p.sizing.dseq_kib = 128;
  p.sizing.dseq_max_kib = 2048;
  REQUIRE(p.chunk_bytes() == 2u << 20);
  p.sizing.dseq_max_kib = 512;
  REQUIRE(p.chunk_bytes() == 512u << 10);
  p.sizing.dseq_kib = 1024;
  p.sizing.dseq_max_kib = 0;
  p.block_bytes = 7776u << 10;
  REQUIRE(calibration::transfer_limit(p.block_bytes, p.read_qd) == p.block_bytes);
  REQUIRE(p.chunk_bytes() == 1u << 20);
  p.sizing.dseq_kib = 16384;
  REQUIRE(p.chunk_bytes() == p.block_bytes);

  auto plain = load("4");
  REQUIRE(!plain.sizing.ssd_count && plain.chunk_bytes() == 1u << 20);
  std::ofstream(profile + ".calibration.json") << "obsolete";
  REQUIRE(!load("4").sizing.ssd_count);
  auto file = pattern + "/calibration.json";
  std::ofstream(file) << R"({"ssd_gib_s":6.865,"h2d_gib_s":24.765,"control_us":2.159,)"
                      << R"("dseq_kib":128,"dseq_max_kib":512,"ssd_count":1,"stripe_kib":128})";
  auto tuned = load("32");
  REQUIRE(tuned.chunk_bytes() == 512u << 10);
  REQUIRE(tuned.storage_identity() == plain.storage_identity());
  REQUIRE(load("4").chunk_bytes() == tuned.chunk_bytes());
  REQUIRE(load("4", "ffff:ff:1e.0").chunk_bytes() == tuned.chunk_bytes());
  std::ofstream(file) << "{}";
  reject([&] { load("4"); });
  std::filesystem::remove_all(pattern);
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
