// SPDX-License-Identifier: Apache-2.0
// Exercise the production submission and polling code without opening a device.
// Replace the clock and NVMe queue operations in this executable only.
#include "../cascadekv-core/storage/spdk/nvme.cpp"

#include <stdexcept>

#define CHECK(x)                            \
  do {                                      \
    if (!(x)) throw std::runtime_error(#x); \
  } while (0)

namespace {
constexpr uint64_t sector = 4096, chunk = 256 * 1024, stripe_sectors = 32;
constexpr unsigned blocks = 4;
uint64_t ticks = 1;
unsigned disks[2];
struct Completion {
  spdk_nvme_cmd_cb callback;
  void* context;
};
struct Queue {
  std::vector<Completion> pending;
};
bool hold = false, fail_reads = false;
std::vector<unsigned char> seen;
}  // namespace

extern "C" uint64_t spdk_get_ticks() {
  return ticks;
}
extern "C" uint64_t spdk_get_ticks_hz() {
  return 1000;
}
extern "C" int spdk_nvme_ns_cmd_read(spdk_nvme_ns* ns, spdk_nvme_qpair* qp,
                                     void*, uint64_t lba, uint32_t count,
                                     spdk_nvme_cmd_cb cb, void* ctx, uint32_t) {
  unsigned d = ns == reinterpret_cast<spdk_nvme_ns*>(&disks[1]);
  CHECK(ns == reinterpret_cast<spdk_nvme_ns*>(&disks[d]));
  CHECK(count && lba % stripe_sectors + count <= stripe_sectors);
  auto start =
      (lba / stripe_sectors * 2 + d) * stripe_sectors + lba % stripe_sectors;
  for (uint64_t i = start; i < start + count; ++i) CHECK(++seen.at(i) == 1);
  reinterpret_cast<Queue*>(qp)->pending.push_back({cb, ctx});
  return 0;
}
extern "C" int32_t spdk_nvme_qpair_process_completions(spdk_nvme_qpair* qp,
                                                       uint32_t) {
  if (hold) return 0;
  auto& pending = reinterpret_cast<Queue*>(qp)->pending;
  int32_t n = pending.size();
  spdk_nvme_cpl cpl{};
  if (fail_reads) cpl.status.sc = 1;
  for (auto& e : pending) e.callback(e.context, &cpl);
  pending.clear();
  return n;
}

namespace {
struct Rank {
  ckv_io io;
  Queue queues[2];
  ~Rank() {
    io.drives.clear();
    io.base = io.shared = nullptr;
    io.addresses = nullptr;
  }
};

void exercise(bool mla) {
  const uint64_t bytes = mla ? 7776 * 1024 : 24 * 1024 * 1024;
  const uint64_t disk_bytes = mla ? bytes : 2 * bytes;
  const uint64_t physical_chunk = mla ? chunk : 2 * chunk;
  const auto stride = mla ? ckv::fence_count(bytes) : disk_bytes / sector;
  std::vector<char> data(2 * disk_bytes);
  std::vector<ckv::ReadFence> flags(2 * stride);
  ckv::SPDKStorageAddress addresses[blocks]{};
  for (unsigned i = 0; i < blocks; ++i) addresses[i].logical = i * disk_bytes;
  seen.assign(blocks * disk_bytes / sector, 0);
  Rank ranks[2];
  for (unsigned r = 0; r < 2; ++r) {
    auto& io = ranks[r].io;
    io.rank = r;
    io.cfg.ranks = 2;
    io.cfg.capacity = blocks;
    io.cfg.block_bytes = bytes;
    io.cfg.read_qd = 2;
    if (mla) io.cfg.format = ckv::KVLayout::Format::Mla;
    io.base = io.shared = data.data();
    io.shared_bytes = data.size();
    io.fences = flags.data();
    io.addresses = addresses;
    io.piece = chunk;
    io.fence_stride = stride;
    io.drives.resize(2);
    for (unsigned d = 0; d < 2; ++d) {
      auto& drive = io.drives[d];
      drive.sector = sector;
      drive.limit = stripe_sectors * sector;
      drive.ns = reinterpret_cast<spdk_nvme_ns*>(&disks[d]);
      drive.read = drive.write =
          reinterpret_cast<spdk_nvme_qpair*>(&ranks[r].queues[d]);
    }
  }
  auto send = [&](unsigned r, unsigned block, uint64_t pos, uint64_t gen,
                  unsigned slot, bool waiter) {
    uint64_t id = 0;
    auto ref = mla ? block : ckv::Profile::pack_extent(1, block);
    int rc = ranks[r].io.submit(false, ref, ckv::flight_id(gen, slot),
                                slot * disk_bytes + pos, pos,
                                std::min(chunk, bytes - pos), &id);
    if (!rc) CHECK(bool(id & CKV_MLA_WAITER) == waiter);
    return rc;
  };
  auto poll = [&](unsigned r, bool joined, uint64_t len = chunk) {
    ckv_result results[16]{};
    int n = ranks[r].io.poll(results, 16);
    CHECK(n >= 0);
    for (int i = 0; i < n; ++i) {
      CHECK(!results[i].status && results[i].completed_bytes == len);
      CHECK(results[i].joined == joined);
    }
    return n;
  };
  // A single fence cannot publish several chunks as one shared read.
  uint64_t id = 0;
  const auto ref = mla ? 2 : ckv::Profile::pack_extent(1, 2);
  CHECK(ranks[0].io.submit(false, ref, ckv::flight_id(1, 0), 0, 0, bytes,
                           &id) == -EINVAL);
  for (unsigned b = 1; b <= blocks; ++b) {
    unsigned owner = b % 2;
    for (uint64_t pos = 0; pos < bytes; pos += chunk) {
      auto len = std::min(chunk, bytes - pos);
      CHECK(!send(1 - owner, b, pos, b, 0, true));
      CHECK(!poll(1 - owner, true));
      CHECK(!send(owner, b, pos, b, 0, false));
      CHECK(poll(owner, false, len) == 1);
      CHECK(poll(1 - owner, true, len) == 1);
    }
  }
  CHECK(std::all_of(seen.begin(), seen.end(), [](auto n) { return n == 1; }));
  const auto before = blocks / 2 * disk_bytes;
  CHECK(ranks[0].io.read_bytes == before && ranks[1].io.read_bytes == before);

  // Six waiters time out together while one owned read still occupies QD 2.
  std::fill(seen.begin(), seen.end(), 0);
  hold = true;
  CHECK(!send(0, 2, 0, 5, 1, false));
  for (unsigned i = 0; i < 6; ++i) CHECK(!send(0, 1, i * chunk, 5, 0, true));
  ticks += 99;
  CHECK(!poll(0, false) && ranks[0].io.read_bytes == before + physical_chunk);
  ++ticks;
  CHECK(!poll(0, false));
  std::fprintf(stderr, "%s QD=2, active reads at takeover: %lu\n",
               mla ? "MLA" : "Qwen",
               (ranks[0].io.read_bytes.load() - before) / physical_chunk);
  CHECK(ranks[0].io.read_bytes == before + 2 * physical_chunk);
  CHECK(send(0, 2, chunk, 5, 1, false) == -EAGAIN);
  CHECK(!send(1, 1, 0, 5, 0, true));
  hold = false;
  unsigned done = 0;
  for (unsigned i = 0; i < 10 && done < 7; ++i) {
    done += poll(0, false);
    CHECK(ranks[0].io.read_bytes <= before + (done + 2) * physical_chunk);
  }
  CHECK(done == 7 && ranks[0].io.read_bytes == before + 7 * physical_chunk);
  CHECK(poll(1, true) == 1 && ranks[1].io.read_bytes == before);
  CHECK(!send(0, 2, chunk, 5, 1, false));
  CHECK(poll(0, false) == 1);

  // A failed takeover must notify the original owner and release the last credit.
  ranks[0].io.cfg.read_qd = 1;
  CHECK(!send(0, 1, 6 * chunk, 5, 0, true));
  ticks += 100;
  CHECK(!poll(0, false));
  CHECK(!send(1, 1, 6 * chunk, 5, 0, true));
  fail_reads = true;
  for (unsigned r = 0; r < 2; ++r) {
    ckv_result result{};
    CHECK(ranks[r].io.poll(&result, 1) == 1);
    CHECK(result.status == -EIO && !result.completed_bytes);
    CHECK(result.joined == (r == 1));
  }
  fail_reads = false;
  CHECK(!send(0, 2, 2 * chunk, 5, 1, false));
  CHECK(poll(0, false) == 1);
}
}  // namespace

int main() {
  exercise(false);
  exercise(true);
}
