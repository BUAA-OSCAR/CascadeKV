// SPDX-License-Identifier: Apache-2.0
// Opt-in test. Writes real data to the scratch SSDs named in the profile.
// Fork before accelerator or EAL startup. Each worker owns its own GPU page pool.
#include "worker.h"
#include "ckv/profile.h"
#include "api.h"
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <thread>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>
#include <numeric>
#include <algorithm>
#include <string>
using namespace cascadekv;
namespace {
bool async_restore = false;
constexpr int max_blocks = 18;
int blocks = max_blocks, pages = blocks * 16;
bool staged = false;
using Clock = std::chrono::steady_clock;
void ok(bool condition, const char* what) {
  if (!condition) throw std::runtime_error(what);
}
void gpu(int rc) {
  if (rc) throw std::runtime_error(device::error_string(rc));
}
struct Message {
  char kind;
  Op ops[max_blocks];
  uint64_t submitted = 0;
};
void send_msg(int fd, const Message& m) {
  ok(send(fd, &m, sizeof m, MSG_NOSIGNAL) == sizeof m,
     "cannot send worker plan");
}
void receive(int fd, Message& m) {
  ok(recv(fd, &m, sizeof m, 0) == sizeof m, "worker or scheduler disconnected");
}
void worker(int fd, int rank, const std::string& name, const std::string& cfg,
            const std::string& socket) {
  auto spec = ckv::Profile::load(cfg.c_str());
  const bool mla = spec.single_mla();
  const int layers = spec.layers;
  const int width = spec.row_bytes();
  ok((spec.ranks == 1 || spec.ranks == 2) && spec.capacity >= uint32_t(blocks),
     "use a TP1 or TP2 profile with room for the test blocks");
  size_t size = spec.block_bytes * blocks;
  gpu(device::select(rank));
  void* pool;
  gpu(device::allocate(&pool, size));
  std::vector<uint64_t> ptrs;
  for (int i = 0; i < (mla ? layers : 1); ++i)
    ptrs.push_back(uintptr_t(pool) + i * (size / layers));
  std::vector<uint64_t> expected(size / 8), result(size / 8);
  uint64_t state = 1 + (spec.primary_only() ? 0 : rank);
  for (auto& x : expected) {
    state = state * 6364136223846793005ull + 1;
    x = state;
  }
  {
    Worker w({rank, int(spec.ranks), rank, 16, layers, width, pages, int(spec.capacity),
              std::max<uint64_t>(256ull << 20, size), cfg, name, ptrs,
              async_restore, socket, "roundtrip", 0, mla});
    send_msg(fd, {'I', {}});
    while (true) {
      Message m;
      receive(fd, m);
      if (m.kind == 'X') break;
      std::vector<Op> ops(m.ops, m.ops + blocks);
      if (m.kind == 'W') {
        gpu(device::to_device(pool, expected.data(), size, nullptr));
        gpu(device::drain(nullptr));
        w.save(ops, 0);
        if (!staged) w.flush();
      } else if (m.kind == 'F') {
        w.flush();
      } else if (m.kind == 'Z') {
        std::fill(result.begin(), result.end(), 0);
        gpu(device::to_device(pool, result.data(), size, nullptr));
        gpu(device::drain(nullptr));
      } else if (m.kind == 'R') {
        const auto before = w.read_bytes();
        if (async_restore) {
          w.submit(std::move(ops), {{"read", blocks}});
          while (w.finished().empty()) std::this_thread::yield();
        } else
          w.restore(ops);
        m.submitted = w.read_bytes() - before;
      } else if (m.kind == 'V') {
        gpu(device::to_host(result.data(), pool, size, nullptr));
        gpu(device::drain(nullptr));
        if (mla && ops.front().skip) {
          // The destination was cleared. A partially cached prefix must
          // stay untouched on all layers, even at a split vector.
          int words = width / sizeof(uint64_t);
          for (int l = 0; l < layers; ++l) {
            for (uint32_t t = 0; t < ops.front().skip; ++t) {
              auto token = ops.front().pages[t / 16] * 16 + t % 16;
              size_t off = (l * pages * 16 + token) * words;
              for (int i = 0; i < words; ++i) {
                ok(!result[off + i], "MLA prefix overwritten");
                result[off + i] = expected[off + i];
              }
            }
          }
        }
        ok(result == expected, "restored GPU bytes differ");
      } else
        throw std::runtime_error("bad worker command");
      send_msg(fd, m);
    }
  }
  gpu(device::release(pool));
}
struct Rank {
  int fd = -1;
  pid_t pid = -1;
  void start(int rank, const std::string& name, const std::string& cfg,
             const std::string& socket) {
    int pair[2];
    ok(!socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, pair),
       "socketpair");
    pid = fork();
    ok(pid >= 0, "fork");
    if (pid == 0) {
      close(pair[0]);
      try {
        worker(pair[1], rank, name, cfg, socket);
      } catch (const std::exception& e) {
        fprintf(stderr, "worker %d: %s\n", rank, e.what());
        _exit(1);
      }
      _exit(0);
    }
    close(pair[1]);
    fd = pair[0];
    Message ack;
    receive(fd, ack);
  }
  bool stop() {
    if (pid < 0) return true;
    Message end{'X', {}};
    send(fd, &end, sizeof end, MSG_NOSIGNAL);
    close(fd);
    int status;
    bool done = waitpid(pid, &status, 0) == pid && WIFEXITED(status) &&
                !WEXITSTATUS(status);
    pid = -1;
    return done;
  }
  ~Rank() { stop(); }
};
struct Engine {
  ckv::Metadata index;
  std::vector<Rank> ranks;
  Engine(std::string id, const char* cfg, const std::string& socket,
         const ckv::Profile& spec)
      : index(socket, cfg, id, "roundtrip", -1, spec.ranks, spec.capacity),
        ranks(spec.ranks) {
    for (unsigned i = 0; i < ranks.size(); ++i) ranks[i].start(i, id, cfg, socket);
  }
  uint64_t run(char kind, const std::vector<Op>& plan = {}) {
    Message m{kind, {}};
    if (!plan.empty()) {
      ok(plan.size() == size_t(blocks), "unexpected number of blocks");
      std::copy(plan.begin(), plan.end(), m.ops);
    }
    for (auto& r : ranks) send_msg(r.fd, m);
    uint64_t total = 0;
    for (auto& r : ranks) {
      receive(r.fd, m);
      total += m.submitted;
    }
    return total;
  }
  void stop() {
    for (auto i = ranks.rbegin(); i != ranks.rend(); ++i)
      ok(i->stop(), "worker shutdown");
  }
};
}  // namespace
int main(int argc, char** argv) try {
  if (argc > 1 && std::string(argv[1]) == "--async") {
    ++argv;
    --argc;
    async_restore = true;
  }
  if (argc > 1 && std::string(argv[1]) == "--staged") {
    ++argv;
    --argc;
    staged = true;
    blocks = 1;
    pages = 16;
  }
  bool recover = argc > 1 && std::string(argv[1]) == "--recover";
  if (recover) {
    ++argv;
    --argc;
  }
  ok(!staged || (argc == 4 && !recover),
     "staging test requires two engines and a fresh index");
  ok(argc == 3 || argc == 4,
     "usage: ckv-roundtrip [--async] [--staged|--recover] writer.json "
     "metadata.sock [reader.json]");
  alarm(120);
  std::string socket = argv[2];
  auto spec = ckv::Profile::load(argv[1]);
  std::string id = "/tmp/ckv-roundtrip-" + std::to_string(getpid());
  Engine writer(id + "-a", argv[1], socket, spec);
  std::unique_ptr<Engine> reader;
  if (argc == 4) {
    auto other = ckv::Profile::load(argv[3]);
    ok(other.ranks == spec.ranks, "roundtrip requires matching TP sizes");
    reader = std::make_unique<Engine>(id + "-b", argv[3], socket, other);
  }
  Engine& target = reader ? *reader : writer;
  std::vector<uint32_t> table(pages);
  for (int i = 0; i < pages; ++i) table[i] = (i * 17 + 1) % pages;
  std::vector<std::string> keys;
  for (int i = 0; i < blocks; ++i) keys.push_back("fixed-" + std::to_string(i));
  auto& index = writer.index;
  // Keep original tickets for the independent-read control. It bypasses the
  // shared window, so the scheduler must release that lease after both ranks finish.
  auto plan_for = [&](const std::vector<ckv::Ticket>& tickets) {
    ok(tickets.size() == size_t(blocks), "incomplete block set");
    std::vector<Op> ops;
    for (auto t : tickets) {
      ok(t.generation, "missing block");
      Op op{t.generation, t.slot, 0, {}, t.lease, t.flight, t.stage};
      std::copy_n(table.begin() + ops.size() * 16, 16, op.pages.begin());
      ops.push_back(op);
    }
    return ops;
  };
  if (!recover) {
    auto writes = plan_for(index.reserve(keys));
    // A flushed Full write may still hit host memory. Use private writes
    // for the SSD trials and exercise retained staging separately.
    if (!staged)
      for (auto& op : writes) op.stage = 0;
    writer.run('W', writes);
  }
  auto acquire = [&](ckv::Metadata& idx) {
    auto deadline = Clock::now() + std::chrono::seconds(1);
    auto tickets = idx.acquire(keys);
    while (staged && tickets.empty() && Clock::now() < deadline)
      tickets = idx.acquire(keys);
    return tickets;
  };
  auto bytes = spec.block_bytes * blocks;
  if (staged) {
    // Keep a second reader pinned until after flush. Neither consumer
    // should submit an NVMe read even when the writer retires first.
    auto a = plan_for(acquire(target.index)), b = plan_for(acquire(index));
    ok(a[0].stage && a[0].stage == b[0].stage, "no shared staging hit");
    target.run('Z');
    ok(target.run('R', a) == 0, "unexpected SSD read from another engine");
    writer.run('F');
    writer.run('Z');
    ok(writer.run('R', b) == 0, "writer lost the pinned window");
    target.run('V');
    writer.run('V');
    reader->stop();
    writer.stop();
    printf("PASS STAGING consumers=%u read_bytes=0 logical_bytes=%lu\n",
           2 * spec.ranks, 2 * spec.ranks * bytes);
    return 0;
  }
  std::vector<double> samples, independent;
  double warmup = 0;
  auto trial = [&](bool baseline, int i) {
    target.run('Z');
    auto start = Clock::now();
    auto tickets = acquire(target.index);
    auto plan = plan_for(tickets);
    if (baseline)
      for (auto& op : plan) op.flight = 0;  // test-only paired control
    auto actual = target.run('R', plan);
    auto elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    if (baseline) target.index.cancel(tickets);
    target.run('F');  // Keep one trial's completions out of the next one.
    ok(actual == bytes * ((spec.primary_only() && !baseline) ? 1 : spec.ranks),
       "unexpected SSD read volume");
    if (i)
      (baseline ? independent : samples).push_back(elapsed);
    else if (!baseline)
      warmup = elapsed;
    if (!i || i == 10) target.run('V');
  };
  for (int i = 0; i < 11; ++i) {
    if (spec.primary_only() && i % 2) trial(true, i);
    trial(false, i);
    if (spec.primary_only() && !(i % 2)) trial(true, i);
  }
  if (spec.single_mla()) {
    target.run('Z');
    auto plan = plan_for(acquire(target.index));
    plan.front().skip = 37;
    target.run('R', plan);
    target.run('V', plan);
    target.run('F');
    printf("MLA prefix check passed skip=37 chunk_bytes=%lu\n",
           spec.chunk_bytes());
  }
  if (spec.primary_only() && reader) {
    writer.run('Z');
    reader->run('Z');
    // The second engine consumes the same windows after the first TP
    // group has already completed both GPU transfers.
    auto a = plan_for(acquire(writer.index)),
         b = plan_for(acquire(reader->index));
    auto actual = writer.run('R', a);
    actual += reader->run('R', b);
    ok(actual == bytes, "duplicate cross-engine SSD reads");
    writer.run('V');
    reader->run('V');
    printf("FANOUT consumers=4 read_bytes=%lu logical_bytes=%lu\n", actual,
           4 * bytes);
  }
  if (!independent.empty()) {
    for (size_t i = 0; i < samples.size(); ++i)
      printf(
          "PAIR i=%zu independent_ms=%.4f merged_ms=%.4f independent_bytes=%lu "
          "merged_bytes=%lu\n",
          i + 1, independent[i] * 1e3, samples[i] * 1e3, 2 * bytes, bytes);
  }
  printf("RESTORE warmup_ms=%.3f samples_ms=", warmup * 1e3);
  for (size_t i = 0; i < samples.size(); ++i)
    printf("%s%.3f", i ? "," : "", samples[i] * 1e3);
  printf("\n");
  if (reader) reader->stop();
  writer.stop();
  auto sec =
      std::accumulate(samples.begin(), samples.end(), 0.) / samples.size();
  printf(
      "PASS mode=%s async=%d replicated=%d blocks=%d bytes_per_rank=%lu "
      "iterations=%zu "
      "mean_ms=%.3f logical_gib_s=%.3f\n",
      reader ? "multi-engine" : "single-engine", async_restore,
      spec.primary_only(), blocks, spec.block_bytes * blocks, samples.size(),
      1000 * sec, double(spec.ranks) * blocks * spec.block_bytes / sec / (1ull << 30));
} catch (const std::exception& e) {
  fprintf(stderr, "roundtrip: %s\n", e.what());
  return 1;
}
