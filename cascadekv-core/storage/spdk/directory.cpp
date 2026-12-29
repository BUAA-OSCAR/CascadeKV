// SPDX-License-Identifier: Apache-2.0
#include "directory_internal.h"
#include <cstdio>
#include <system_error>
#ifdef CKV_POOL_OFFLINE
#include <sys/random.h>
extern "C" uint64_t ckv_blob_first_lba(struct spdk_blob*);
#endif

namespace ckv::catalog {
std::string identity(const Profile& p) {
  std::string s = "ckv-directory-v2/" + std::to_string(p.store_gib) + "/" +
                  std::to_string(p.offset_bytes);
  for (auto& dev : p.devices) s += "/" + dev;
  return s;
}
namespace detail {
std::string hex(const UUID& v) {
  const char* digits = "0123456789abcdef";
  std::string result;
  for (auto c : v) {
    result += digits[c >> 4];
    result += digits[c & 15];
  }
  return result;
}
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

void Directory::remember(Id id, uint64_t off) {
  check(off && off % cluster == 0 && off / cluster < cfg.store_gib &&
            locations.insert(off).second && addresses.emplace(id, off).second,
        "invalid or overlapping thick blob");
}

void Directory::claim(Id id) {
  check(addresses.count(id) && referenced.insert(id).second,
        "missing or multiply referenced blob");
}

void Directory::load() {
  Completion c;
  spdk_bs_get_super(bs, Completion::created, &c);
  c.wait(poll);
  root = c.id;
  claim(root);
  Image alt;
  const auto base = addresses.at(root);
  bool a = read(base, io), b = alt.read(base + bank, io);
  check(a || b, "both directory copies invalid");
  const auto& other = alt.header;
  if (a && b) {
    check(header.store == other.store && header.version == other.version,
          "directory UUID or version mismatch");
    if (header.epoch == other.epoch)
      check(!std::memcmp(&header, &other, sizeof(Header)),
            "divergent directory copies");
  }
  degraded = !a || !b || header.epoch != other.epoch;
  if (!a || (b && other.epoch > header.epoch)) {
    active = 1;
    static_cast<Image&>(*this) = std::move(alt);
  }
  if (degraded)
    std::fprintf(stderr, "ckv: degraded directory, using generation %lu\n",
                 header.epoch);
  if (shared()) validate_space();
}

#ifdef CKV_POOL_OFFLINE
UUID uuid() {
  UUID v{};
  check(getrandom(v.data(), v.size(), 0) == ssize_t(v.size()),
        "getrandom failed");
  v[6] = (v[6] & 15) | 64;
  v[8] = (v[8] & 63) | 128;
  return v;
}
Id Directory::allocate() {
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

void Directory::release(Id id) {
  Completion c;
  spdk_bs_delete_blob(bs, id, Completion::done, &c);
  c.wait(poll);
}

// Publish the payload before its header, inactive bank first.
void Directory::publish() {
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

void Directory::format() {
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
#endif
}  // namespace detail

Index open(const Profile& cfg, spdk_blob_store* bs,
           const std::vector<SPDKStorageAddress>& found,
           SPDKStorageAddress* map, std::string& tag, const Poll& poll,
           const Transfer& io) {
  check(spdk_bs_get_cluster_size(bs) == cluster &&
            spdk_bs_get_io_unit_size(bs) == page,
        "unexpected named store geometry");
  detail::Directory d(cfg, bs, poll, io);
  for (auto& a : found) d.remember(a.blob_id, a.logical);
#ifdef CKV_POOL_OFFLINE
  if (cfg.action == Profile::Action::Format) {
    d.format();
    return {};
  }
#endif
  return d.select(map, tag);
}
}  // namespace ckv::catalog
