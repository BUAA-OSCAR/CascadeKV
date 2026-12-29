// SPDX-License-Identifier: Apache-2.0
#include "file_blob.h"
#include <stdexcept>
#include <cerrno>

namespace ckv::file {
void Pool::offline_io(const Profile& profile, bool write, uint64_t id,
                      size_t pos, void* data, size_t n) {
  auto stride = profile.disk_bytes();
  if (!id || id > profile.extent_count() || pos >= stride || !n ||
      n > stride - pos)
    throw std::out_of_range("outside file extent");
  auto a = file::locate(id, stride);
  auto fd = open_blob(a.file);
  auto off = a.offset + pos;
  auto done = write ? TEMP_FAILURE_RETRY(pwrite(fd, data, n, off))
                    : TEMP_FAILURE_RETRY(pread(fd, data, n, off));
  if (done < 0) check(-1, "offline direct I/O");
  if (size_t(done) != n) throw std::runtime_error("short offline direct I/O");
}
}  // namespace ckv::file
