// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "blob.h"
#include <functional>

struct spdk_blob_store;
namespace ckv::catalog {
constexpr uint64_t cluster = 1ull << 30;
constexpr size_t snapshot_offset = 1u << 20;
std::string identity(const Profile&);
using Poll = std::function<void()>;
using Transfer = std::function<void(bool, uint64_t, void*, size_t)>;
// Only the selected pool's snapshot span is opened by the primary.
struct Index {
  std::vector<uint64_t> blobs;
  uint64_t offset = 0;  // snapshot header offset in the first blob
};
Index open(const Profile&, spdk_blob_store*,
           const std::vector<SPDKStorageAddress>&, SPDKStorageAddress*,
           std::string&, const Poll&, const Transfer&);
}  // namespace ckv::catalog
