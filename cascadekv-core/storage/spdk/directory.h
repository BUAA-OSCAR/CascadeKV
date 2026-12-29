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
// Exclusive Blobstore owner only. Return the selected pool's index blob.
uint64_t open(const Profile&, spdk_blob_store*, const std::vector<SPDKStorageAddress>&,
              SPDKStorageAddress*, std::string&, const Poll&, const Transfer&);
}  // namespace ckv::catalog
