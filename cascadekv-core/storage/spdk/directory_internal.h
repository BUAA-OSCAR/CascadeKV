// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "directory_format.h"
#include <spdk/blob.h>
#include <map>
#include <set>
#include <system_error>

namespace ckv::catalog::detail {
using Action = Profile::Action;
constexpr uint64_t pool_magic = 0x324c4f50564b4343ull;
struct Descriptor {
  uint64_t magic;
  UUID store, uuid;
  uint64_t stride, capacity;
  uint32_t count, checksum;
  char layout[80];
};
static_assert(sizeof(Descriptor) == 144);

struct Completion {
  bool ready = false;
  int error = 0;
  Id id = SPDK_BLOBID_INVALID;
  spdk_blob* blob = nullptr;
  static void done(void* ctx, int rc) {
    auto& c = *static_cast<Completion*>(ctx);
    c.ready = true;
    c.error = rc;
  }
  static void created(void* ctx, Id id, int rc) {
    static_cast<Completion*>(ctx)->id = id;
    done(ctx, rc);
  }
  static void opened(void* ctx, spdk_blob* b, int rc) {
    static_cast<Completion*>(ctx)->blob = b;
    done(ctx, rc);
  }
  void wait(const Poll& poll) {
    while (!ready) poll();
    if (error)
      throw std::system_error(-error, std::generic_category(), "SPDK catalog");
  }
};
std::string hex(const UUID&);
uint64_t containers(uint64_t capacity, uint64_t stride);
uint64_t metadata_size(uint64_t capacity);

// Exists only while opening a store. No catalog object is kept on the I/O path.
struct Directory : Image {
  const Profile& cfg;
  spdk_blob_store* bs;
  const Poll& poll;
  const Transfer& io;
  std::map<Id, uint64_t> addresses;
  std::set<uint64_t> locations;
  std::set<Id> referenced;
  Id root = SPDK_BLOBID_INVALID;
  unsigned active = 0;
  bool degraded = false;

  Directory(const Profile& p, spdk_blob_store* store, const Poll& fn,
            const Transfer& rw)
      : cfg(p), bs(store), poll(fn), io(rw) {}

  void remember(Id id, uint64_t off);
  void claim(Id id);
  void load();
  Id metadata_blob(uint64_t slot) const;
  std::vector<bool> occupied() const;
  void validate_space();
  void transfer(const Entry& e, bool write, uint64_t off, void* data, size_t n);
  Index index_for(const Entry& e) const;
  std::vector<Id> descriptor(const Entry& e);
  Index select(SPDKStorageAddress* map, std::string& tag);

  size_t scan(std::vector<Id>& ids);
  const Entry& checked_entry(size_t selected) const;
  Index bind(const Entry&, const std::vector<Id>&, SPDKStorageAddress*,
             std::string&);
};

// Only the offline CLI may change the catalog.
struct Editor : Directory {
  using Directory::Directory;
  static UUID uuid();
  Index select(SPDKStorageAddress* map, std::string& tag);
  Id allocate();
  void release(Id id);
  void reserve(Entry& e, uint64_t data_count);
  std::vector<Id> detach_unused();
  void publish();
  void format();
  void create();
  void describe(const Entry&, size_t blobs) const;
  bool manage(size_t selected);
  void erase_pool(size_t selected, const std::vector<Id>& ids);
};
}  // namespace ckv::catalog::detail
