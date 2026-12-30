// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <sys/socket.h>
#include <sys/un.h>

#include <cstring>
#include <stdexcept>
#include "ckv/metadata.h"

namespace ckv {
enum Method : uint32_t {
  Join = 1,
  Lookup,
  Reserve,
  Commit,
  Release,
  Cancel,
  Evictions,
  ReadDone,
  Flush,
  Probe,
};
constexpr char protocol[] = "extent-map-v5";
constexpr size_t max_keys = 1024;
constexpr size_t max_packet = 128 * 1024;
inline sockaddr_un address(const std::string& path) {
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (path.empty() || path.front() != '/' ||
      path.size() >= sizeof(addr.sun_path))
    throw std::invalid_argument("expected absolute metadata socket path");
  memcpy(addr.sun_path, path.c_str(), path.size() + 1);
  return addr;
}
inline void validate_key(const std::string& key) {
  if (key.empty() || key.size() > 120)
    throw std::invalid_argument("invalid key size");
}
inline std::string pack(const std::string* keys, size_t count) {
  std::string out;
  if (count > max_keys) throw std::length_error("too many keys");
  for (size_t i = 0; i < count; ++i) {
    const auto& key = keys[i];
    validate_key(key);
    out.push_back(char(key.size()));
    out += key;
  }
  return out;
}
inline std::string pack(const std::vector<std::string>& keys) {
  return pack(keys.data(), keys.size());
}
inline std::vector<std::string> unpack(const std::string& bytes) {
  std::vector<std::string> out;
  for (size_t i = 0; i < bytes.size();) {
    auto len = static_cast<unsigned char>(bytes[i++]);
    if (!len || len > 120 || len > bytes.size() - i || out.size() == max_keys)
      throw std::invalid_argument("malformed message");
    out.push_back(bytes.substr(i, len));
    i += len;
  }
  return out;
}
inline std::string encode(const std::vector<Ticket>& tickets) {
  if (tickets.empty()) return {};
  return {reinterpret_cast<const char*>(tickets.data()),
          tickets.size() * sizeof(Ticket)};
}
inline std::vector<Ticket> decode(const std::string& data) {
  if (data.size() % sizeof(Ticket) || data.size() > max_keys * sizeof(Ticket))
    throw std::invalid_argument("malformed tickets");
  std::vector<Ticket> out(data.size() / sizeof(Ticket));
  if (!data.empty()) std::memcpy(out.data(), data.data(), data.size());
  return out;
}
}  // namespace ckv
