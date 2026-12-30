// SPDX-License-Identifier: Apache-2.0
// Blob allocation and catalog mutations are linked only into ckv-pool.
#include "directory_internal.h"
#include <cstdio>
#include <sys/random.h>
extern "C" uint64_t ckv_blob_first_lba(struct spdk_blob*);

namespace ckv::catalog::detail {
static UUID uuid() {
  UUID v{};
  check(getrandom(v.data(), v.size(), 0) == ssize_t(v.size()),
        "getrandom failed");
  v[6] = (v[6] & 15) | 64;
  v[8] = (v[8] & 63) | 128;
  return v;
}
Id Editor::allocate() {
  spdk_blob_opts opts{};
  spdk_blob_opts_init(&opts, sizeof(opts));
  opts.num_clusters = 1;
  opts.use_extent_table = false;
  opts.clear_method = BLOB_CLEAR_WITH_NONE;
  Completion c, o, close;
  spdk_bs_create_blob_ext(bs, &opts, Completion::created, &c);
  c.wait(poll);
  spdk_bs_open_blob(bs, c.id, Completion::opened, &o);
  o.wait(poll);
  auto off = ckv_blob_first_lba(o.blob) * page;
  spdk_blob_close(o.blob, Completion::done, &close);
  close.wait(poll);
  remember(c.id, off);
  return c.id;
}

void Editor::release(Id id) {
  Completion c;
  spdk_bs_delete_blob(bs, id, Completion::done, &c);
  c.wait(poll);
}

// Publish the payload before its header, inactive bank first.
void Editor::publish() {
  auto payload = encode();
  std::array<unsigned char, page> buf{};
  std::memcpy(buf.data(), &header, sizeof(header));
  for (auto i : {1 - active, active}) {
    auto off = addresses.at(root) + bank * i;
    if (!payload.empty()) io(true, off + page, payload.data(), payload.size());
    io(true, off, buf.data(), page);
    Image copy;
    check(copy.read(off, io) &&
              !std::memcmp(&copy.header, &header, sizeof(header)),
          "directory readback failed");
  }
}

void Editor::format() {
  root = allocate();
  header.magic = root_v3;
  header.version = 3;
  header.store = uuid();
  publish();
  Completion c;
  spdk_bs_set_super(bs, root, Completion::done, &c);
  c.wait(poll);
  std::printf("formatted store=%s size=%lu GiB\n", hex(header.store).c_str(),
              cfg.store_gib);
}

// Only allocate the clusters touched by a new pool. Holes from deleted
// pools preserve every other logical offset until the directory commits.
void Editor::reserve(Entry& e, uint64_t data_count) {
  const auto free = spdk_bs_free_cluster_count(bs);
  check(data_count <= free, "not enough space for pool and metadata");
  if (!shared()) {
    check(metadata_size(e.capacity) <= cluster,
          "pool index exceeds metadata blob");
    check(data_count < free && size(entries.size() + 1, 0) <= bank - page,
          "not enough space for pool and metadata");
    e.meta = allocate();
    return;
  }
  e.bytes = metadata_size(e.capacity);
  const auto limit = cfg.store_gib * cluster;
  e.meta = first_fit(e.bytes, limit);
  check(e.meta <= limit && e.bytes <= limit - e.meta,
        "metadata space exhausted");
  const auto last = (e.meta + e.bytes - 1) / cluster;
  if (extensions.size() < last) extensions.resize(last, SPDK_BLOBID_INVALID);
  check(size(entries.size() + 1, extensions.size()) <= bank - page,
        "directory full");
  const auto first = std::max<uint64_t>(1, e.meta / cluster);
  uint64_t needed = 0;
  for (auto k = first; k <= last; ++k)
    needed += metadata_blob(k) == SPDK_BLOBID_INVALID;
  check(needed <= free - data_count, "not enough space for pool and metadata");
  for (auto k = first; k <= last; ++k) {
    auto& id = extensions[k - 1];
    if (id == SPDK_BLOBID_INVALID) {
      id = allocate();
      claim(id);
    }
  }
}

std::vector<Id> Editor::detach_unused() {
  std::vector<Id> retired;
  auto used = occupied();
  for (size_t i = 0; i < extensions.size(); ++i) {
    auto& id = extensions[i];
    if (!used[i + 1] && id != SPDK_BLOBID_INVALID) {
      retired.push_back(id);
      id = SPDK_BLOBID_INVALID;
    }
  }
  while (!extensions.empty() && extensions.back() == SPDK_BLOBID_INVALID)
    extensions.pop_back();
  return retired;
}

void Editor::create() {
  auto n = containers(cfg.capacity, cfg.disk_bytes());
  Entry e{uuid(), 0, cfg.disk_bytes(), cfg.capacity, {}, {}, 0};
  check(cfg.shape_id().size() < sizeof(e.layout), "layout name too long");
  reserve(e, n);
  std::snprintf(e.name, sizeof(e.name), "%s", cfg.pool_name.c_str());
  std::snprintf(e.layout, sizeof(e.layout), "%s", cfg.shape_id().c_str());
  Bytes buf(page + aligned(n * sizeof(Id)));
  Descriptor d{pool_magic, header.store, e.uuid, e.stride,
               e.capacity, uint32_t(n),  0,      {}};
  std::memcpy(d.layout, e.layout, sizeof(d.layout));
  for (size_t i = 0; i < n; ++i) {
    Id id = allocate();
    std::memcpy(buf.data() + page + sizeof(id) * i, &id, sizeof(id));
  }
  std::memcpy(buf.data(), &d, sizeof(d));
  d.checksum = spdk_snapshot::crc(buf.data(), buf.size());
  std::memcpy(buf.data(), &d, sizeof(d));
  transfer(e, true, 0, buf.data(), buf.size());
  std::array<unsigned char, 2 * page> empty{};
  transfer(e, true, snapshot_offset, empty.data(), empty.size());
  entries.push_back(e);
  // Verify before the new entry becomes reachable.
  descriptor(e);
  publish();
}
}  // namespace ckv::catalog::detail
