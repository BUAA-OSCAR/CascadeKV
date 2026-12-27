// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/snapshot.h"
#include <spdk/crc32.h>
#include <cstring>
#include <stdexcept>

namespace ckv::spdk_snapshot {
constexpr uint64_t magic = 0x31424F4C424B4343ULL;
struct Header {
  uint64_t signature, generation;
  uint32_t count, identity_len, payload_crc, header_crc;
  char identity[Snapshot::page - 32];
};
static_assert(sizeof(Header) == Snapshot::page);
struct Record {
  uint64_t version;
  uint32_t slot, length;
  char key[120];
};
static_assert(sizeof(Record) == Snapshot::row_size);
inline uint32_t crc(const void* p, size_t n) {
  return n ? ~spdk_crc32c_update(p, n, UINT32_MAX) : 0;
}
inline void seal(Header& h, const std::string& identity) {
  h.identity_len = identity.size();
  std::memset(h.identity, 0, sizeof(h.identity));
  std::memcpy(h.identity, identity.data(), identity.size());
  h.header_crc = 0;
  h.header_crc = crc(&h, sizeof(h));
}
inline bool valid(Header h) {
  auto expected = h.header_crc;
  h.header_crc = 0;
  return h.signature == magic && h.generation && crc(&h, sizeof(h)) == expected;
}

// Same committed payload, padding and CRC as recovery. Never repair the
// mirrors, create a snapshot, or need a vLLM fingerprint during a probe.
template <class Read>
std::vector<char> payload(const Header& h, uint32_t capacity, uint32_t shards,
                          Read read) {
  if (h.count > capacity || !h.identity_len || h.identity_len > sizeof(h.identity))
    throw std::runtime_error("invalid snapshot geometry");
  std::vector<char> bytes(Snapshot::bank_size(h.count, shards));
  const auto offset = 2 * Snapshot::page +
                      (h.generation % 2) * Snapshot::bank_size(capacity, shards);
  if (!bytes.empty()) read(offset, bytes.data(), bytes.size());
  if (crc(bytes.data(), bytes.size()) != h.payload_crc)
    throw std::runtime_error("SPDK snapshot checksum mismatch");
  return bytes;
}

// An empty result permits temporary use of uncommitted data blobs only
// under the primary's startup lock. A populated pool is always read-only.
template <class Read>
std::vector<uint64_t> probe_ids(uint32_t capacity, uint32_t shards,
                                size_t limit, Read read) {
  Header heads[2]{}, zero{};
  read(0, heads, sizeof(heads));
  const Header* best = nullptr;
  for (const auto& h : heads) {
    if (valid(h) && (!best || h.generation > best->generation)) best = &h;
  }
  if (!best) {
    for (const auto& h : heads)
      if (std::memcmp(&h, &zero, sizeof(h)))
        throw std::runtime_error("invalid calibration snapshot headers");
    return {};
  }
  if (!best->count && std::memcmp(heads, heads + 1, sizeof(Header)))
    throw std::runtime_error("recover snapshot mirrors before calibrating an empty pool");
  auto bytes = payload(*best, capacity, shards, read);
  std::vector<uint64_t> ids;
  const size_t stride = sizeof(Record) + shards * sizeof(uint64_t);
  for (size_t i = 0; i < best->count && ids.size() < limit; ++i) {
    auto src = bytes.data() + i * stride + sizeof(Record);
    for (size_t j = 0; j < shards && ids.size() < limit; ++j) {
      uint64_t id;
      std::memcpy(&id, src + j * sizeof(id), sizeof(id));
      ids.push_back(id);
    }
  }
  return ids;
}
}  // namespace ckv::spdk_snapshot
