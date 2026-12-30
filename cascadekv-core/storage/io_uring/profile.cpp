// SPDX-License-Identifier: Apache-2.0
#include "ckv/profile.h"
#include "ckv/config.h"
#include "ckv/io.h"
#include "file_blob.h"
#include <fcntl.h>
#include <filesystem>
#include <string_view>

namespace ckv {
void Profile::load_storage(Config cfg, const char* path) {
  if (std::string_view(cfg.text("backend")) != "io_uring")
    throw std::invalid_argument("expected io_uring backend");
  storage_path = cfg.text("storage_path");
  if (!std::filesystem::path(storage_path).is_absolute() ||
      std::filesystem::path(storage_path).lexically_normal() == "/")
    throw std::invalid_argument("expected an absolute, dedicated storage_path");
  if (single_mla() && replicated()) {
    if (cfg.has("mla_balanced_reads") && !cfg.flag("mla_balanced_reads"))
      throw std::invalid_argument("MLA ranks share reads automatically");
    if (cfg.has("mla_read_pool_mib"))
      pool_bytes = uint64_t(cfg.number("mla_read_pool_mib", 497664)) << 20;
  }
  capacity = cfg.capacity_blocks(disk_bytes());
  if (disk_bytes() > (1ull << 30) || extent_count() > UINT64_MAX / disk_bytes())
    throw std::invalid_argument("invalid io_uring geometry");
  if (!path) return;  // Offline tools check the layout when opening the pool.
  file::Fd root;
  root.fd = open(storage_path.c_str(), O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
  if (root.fd < 0 && errno == ENOENT) return;
  file::check(root, "open pool directory");
  file::PoolFiles files(root, *this);
  files.read_layout(root, *this, false);
}

std::string Profile::storage_identity(bool) const {
  auto layout = shape_id();
  return std::string("uring/") + layout + "/" + std::to_string(capacity) +
         "/" + std::to_string(disk_bytes()) + "/uuid:" + pool_uuid;
}
std::string Profile::session_suffix() const {
  // A detached copy shares its UUID, never its live worker session.
  return "|path/" + storage_path;
}
}  // namespace ckv
