// SPDX-License-Identifier: Apache-2.0
#include "directory_internal.h"
#include <cstdio>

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
    check(header.store == other.store, "directory UUID mismatch");
    if (header.epoch == other.epoch)
      check(!std::memcmp(&header, &other, sizeof(Header)),
            "divergent directory copies");
  }
  degraded = !a || !b || header.epoch != other.epoch;
  if (!a || (b && other.epoch > header.epoch)) {
    active = 1;
    static_cast<Image&>(*this) = std::move(alt);
  }
  check(cfg.member_uuid == UUID{} || cfg.member_uuid == header.store,
        "member and catalog UUID differ");
  if (degraded)
    std::fprintf(stderr, "ckv: degraded directory, using generation %lu\n",
                 header.epoch);
  validate_space();
}

}  // namespace detail

Index open(const Profile& cfg, spdk_blob_store* bs,
           const std::vector<SPDKStorageAddress>& found,
           SPDKStorageAddress* map, std::string& tag, const Poll& poll,
           const Transfer& io) {
  check(spdk_bs_get_cluster_size(bs) == cluster &&
            spdk_bs_get_io_unit_size(bs) == page,
        "unexpected named store geometry");
#ifdef CKV_POOL_OFFLINE
  detail::Editor d(cfg, bs, poll, io);
#else
  detail::Directory d(cfg, bs, poll, io);
#endif
  for (auto& a : found) d.remember(a.blob_id, a.logical);
  return d.select(map, tag);
}
}  // namespace ckv::catalog
