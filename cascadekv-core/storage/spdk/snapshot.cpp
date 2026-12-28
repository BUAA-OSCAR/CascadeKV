// SPDX-License-Identifier: Apache-2.0
#include "ckv/pool.h"
#include "snapshot_format.h"
#include <cstring>
#include <stdexcept>
#include <unordered_set>

namespace ckv {
using namespace spdk_snapshot;

Snapshot::Snapshot(SnapshotDevice& d, uint32_t n, std::string id)
    : device(d), capacity(n), identity(std::move(id)) {
  if (!capacity || identity.empty() ||
      identity.size() > sizeof(Header::identity))
    throw std::invalid_argument("invalid snapshot geometry or identity");
}

bool pristine(SnapshotDevice& device) {
  Header heads[2]{}, empty[2]{};
  device.transfer(false, 0, heads, sizeof(heads));
  return !std::memcmp(heads, empty, sizeof(heads));
}

std::vector<IndexRow> Snapshot::load(std::string* inspect_prefix) {
  broken = true;
  Header heads[2]{};
  device.transfer(false, 0, heads, sizeof(heads));
  const Header* best = nullptr;
  for (const auto& h : heads) {
    if (!valid(h)) continue;
    if (h.identity_len > sizeof(h.identity) ||
        !matches({h.identity, h.identity_len}, inspect_prefix))
      throw std::runtime_error("incompatible SPDK snapshot pool");
    if (!best || h.generation > best->generation) best = &h;
  }
  if (!best) {
    Header zero{};
    for (auto& h : heads)
      if (std::memcmp(&h, &zero, sizeof(h)))
        throw std::runtime_error(
            "invalid SPDK snapshot headers, expected a fresh zeroed range");
    generation = 0;
    broken = false;
    if (!inspect_prefix) save({});
    return {};
  }
  auto h = *best;
  auto bytes = payload(h, capacity, [&](auto off, auto* dst, auto n) {
    device.transfer(false, off, dst, n);
  });
  std::vector<IndexRow> rows;
  rows.reserve(h.count);
  std::vector<bool> taken(capacity);
  std::unordered_set<std::string> keys;
  for (size_t i = 0; i < h.count; ++i) {
    Record r;
    auto* src = bytes.data() + i * stride();
    std::memcpy(&r, src, sizeof(r));
    // For paged KV the high half of the key length records writer TP. Keep
    // the entire 64-bit Blobstore ID intact, including its generation.
    uint64_t writer = 0;
    if (device.page_tags) {
      writer = r.length >> 16;
      if (!Profile::page_tp(writer))
        throw std::runtime_error("invalid snapshot writer TP");
      r.length &= 0xffff;
    }
    if (!r.version || r.version == UINT64_MAX || r.slot >= capacity ||
        taken[r.slot] || !r.length || r.length > sizeof(r.key) ||
        !keys.emplace(r.key, r.length).second)
      throw std::runtime_error("invalid SPDK snapshot entry");
    taken[r.slot] = true;
    uint64_t id;
    std::memcpy(&id, src + sizeof(r), sizeof(id));
    auto ref = device.runtime_id(id);
    if (writer) {
      if (!ref || ref > capacity) throw std::runtime_error("invalid page blob");
      ref |= writer << 32;
    }
    rows.push_back({r.slot, r.version, {r.key, r.length}, ref});
  }
  std::sort(rows.begin(), rows.end(),
            [](const auto& a, const auto& b) { return a.version < b.version; });
  if (inspect_prefix) return rows;
  // Repair a torn mirror from the last valid header.
  const int active = best - heads;
  for (int i : {1 - active, active}) {
    if (!std::memcmp(&heads[i], &h, sizeof(h))) continue;
    device.transfer(true, i * page, &h, page);
  }
  generation = h.generation;
  broken = false;
  return rows;
}

void Snapshot::save(const std::vector<IndexRow>& rows) {
  if (broken) throw std::runtime_error("reload snapshot after failed I/O");
  if (rows.size() > capacity || generation == UINT64_MAX)
    throw std::runtime_error("snapshot capacity exceeded");
  std::vector<char> bytes(padded(rows.size()));
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto& row = rows[i];
    if (!row.version || row.slot >= capacity || row.key.empty() ||
        row.key.size() > sizeof(Record::key) || !row.extent)
      throw std::runtime_error("invalid snapshot row");
    Record r{row.version, row.slot, uint32_t(row.key.size()), {}};
    if (device.page_tags) {
      const auto tp = row.extent >> 32;
      if (!Profile::page_tp(tp))
        throw std::runtime_error("invalid page writer TP");
      r.length |= uint32_t(tp) << 16;
    }
    std::memcpy(r.key, row.key.data(), row.key.size());
    auto* dst = bytes.data() + i * stride();
    std::memcpy(dst, &r, sizeof(r));
    auto id = device.persistent_id(device.page_tags ? uint32_t(row.extent)
                                                    : row.extent);
    std::memcpy(dst + sizeof(r), &id, sizeof(id));
  }
  Header h{magic,
           generation + 1,
           uint32_t(rows.size()),
           0,
           crc(bytes.data(), bytes.size()),
           0,
           {}};
  seal(h, identity);
  // Write the inactive bank first. Retiring slots remain quarantined
  // until both header writes complete with FUA.
  broken = true;
  if (!bytes.empty())
    device.transfer(true, bank(h.generation), bytes.data(), bytes.size());
  device.transfer(true, 0, &h, page);
  device.transfer(true, page, &h, page);
  generation = h.generation;
  broken = false;
}
}  // namespace ckv
