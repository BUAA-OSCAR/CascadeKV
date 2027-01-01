// SPDX-License-Identifier: Apache-2.0
#include "wire.h"
#include <sys/mman.h>
#include <sys/stat.h>
#include "ckv/profile.h"

#include <sys/socket.h>
#include <unistd.h>
#include <system_error>
#include <algorithm>
#include <array>
namespace ckv {

namespace {
// After the registration reply, each worker receives
// one descriptor per packet, first the shared table, then the completion socket.
struct Descriptor {
  char byte = 0;
  iovec data{&byte, 1};
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
  msghdr msg{};
  Descriptor() {
    msg.msg_iov = &data;
    msg.msg_iovlen = 1;
    msg.msg_control = control;
    msg.msg_controllen = sizeof(control);
  }
  int receive(int socket) {
    auto n = TEMP_FAILURE_RETRY(recvmsg(socket, &msg, MSG_CMSG_CLOEXEC));
    if (n < 0)
      throw std::system_error(errno, std::generic_category(),
                              "receive metadata descriptor");
    if (n != 1) throw std::runtime_error("missing metadata descriptor");
    auto* h = CMSG_FIRSTHDR(&msg);
    if (!h || h->cmsg_level != SOL_SOCKET || h->cmsg_type != SCM_RIGHTS ||
        h->cmsg_len != CMSG_LEN(sizeof(int)))
      throw std::runtime_error("invalid metadata descriptor");
    int fd;
    std::memcpy(&fd, CMSG_DATA(h), sizeof(fd));
    return fd;
  }
  bool send(int socket, int fd) {
    auto* h = CMSG_FIRSTHDR(&msg);
    h->cmsg_level = SOL_SOCKET;
    h->cmsg_type = SCM_RIGHTS;
    h->cmsg_len = CMSG_LEN(sizeof(fd));
    std::memcpy(CMSG_DATA(h), &fd, sizeof(fd));
    return TEMP_FAILURE_RETRY(sendmsg(socket, &msg, MSG_NOSIGNAL)) == 1;
  }
};
}  // namespace
int SharedTable::share(int socket) const {
  int ends[2];
  if (socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, ends)) return -1;
  bool ok =
      Descriptor{}.send(socket, fd_) && Descriptor{}.send(socket, ends[1]);
  close(ends[1]);
  if (ok) return ends[0];
  close(ends[0]);
  return -1;
}
SharedTable::SharedTable(uint32_t windows, uint32_t shards, uint32_t capacity,
                         int socket)
    : windows_(windows), shards_(shards), capacity_(capacity) {
  bytes_ = sizeof(uint64_t) * (size_t(windows) * shards + size_t(capacity) * 2);
  const auto bytes = bytes_;
  fd_ = socket < 0 ? memfd_create("ckv-stages", MFD_CLOEXEC)
                   : Descriptor{}.receive(socket);
  if (fd_ < 0)
    throw std::system_error(errno, std::generic_category(),
                            "create staging table");
  struct stat st{};
  if ((socket < 0 && ftruncate(fd_, bytes)) || fstat(fd_, &st) ||
      st.st_size != static_cast<off_t>(bytes)) {
    close(fd_);
    throw std::runtime_error("inconsistent staging table size");
  }
  cells_ = static_cast<uint64_t*>(
      mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0));
  if (cells_ == MAP_FAILED) {
    auto error = errno;
    close(fd_);
    throw std::system_error(error, std::generic_category(),
                            "map staging table");
  }
}
SharedTable::~SharedTable() {
  munmap(cells_, bytes_);
  close(fd_);
}
static_assert(__atomic_always_lock_free(sizeof(uint64_t), nullptr));
// Publication precedes the reserve reply. A writer or a read lease pins
// the entire mapping until completion, including every chunk in the plan.
void SharedTable::map(uint32_t slot, uint64_t generation, uint64_t extent) {
  if (slot >= capacity_ || !generation || !extent)
    throw std::logic_error("invalid storage mapping");
  auto row = mapping(slot);
  row[1] = extent;
  __atomic_store_n(row, generation, __ATOMIC_RELEASE);
}
uint64_t SharedTable::unmap(uint32_t slot) {
  auto row = mapping(slot);
  __atomic_store_n(row, 0, __ATOMIC_RELEASE);
  return row[1];
}
uint64_t SharedTable::resolve(uint32_t slot, uint64_t generation) const {
  if (slot >= capacity_ || !generation)
    throw std::out_of_range("invalid storage lookup");
  auto row = mapping(slot);
  if (__atomic_load_n(row, __ATOMIC_ACQUIRE) != generation)
    throw std::runtime_error("stale storage mapping");
  return row[1];
}
uint64_t Metadata::extent(uint32_t slot, uint64_t generation) const {
  if (!publication_) throw std::logic_error("only workers resolve extents");
  return publication_->resolve(slot, generation);
}
void SharedTable::stage(int rank, uint32_t window, uint64_t version) {
  if (rank < 0 || rank >= int(shards_) || !window || window > windows_ ||
      !version)
    throw std::out_of_range("invalid staging publication");
  __atomic_store_n(cells_ + size_t(rank) * windows_ + window - 1, version,
                   __ATOMIC_RELEASE);
}
bool SharedTable::staged(uint32_t window, uint64_t version) const {
  for (int i = 0; i < int(shards_); ++i)
    if (__atomic_load_n(cells_ + size_t(i) * windows_ + window - 1,
                        __ATOMIC_ACQUIRE) != version)
      return false;
  return true;
}
void Metadata::publish(uint32_t stage, uint64_t version) {
  if (!publication_ || !plan_.kv.writes(rank_))
    throw std::logic_error("only shard writers can publish staging");
  publication_->stage(plan_.kv.shard(rank_), stage, version);
}
Metadata::Metadata(const std::string& socket_path, const std::string& profile,
                   const std::string& engine, const std::string& fingerprint,
                   int rank, int ranks, int capacity)
    : rank_(rank) {
  auto cfg = Profile::load(profile.c_str());
  if (ranks != int(cfg.ranks) || capacity != int(cfg.capacity) || rank < -1 ||
      rank >= ranks)
    throw std::invalid_argument("inconsistent metadata layout");
  auto addr = address(socket_path);
  fd_ = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
  if (fd_ < 0)
    throw std::system_error(errno, std::generic_category(), "metadata socket");
  try {
    timeval limit{5, 0};
    if (setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof(limit)) ||
        setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &limit, sizeof(limit)))
      throw std::system_error(errno, std::generic_category(),
                              "metadata timeout");
    // bind() publishes the path before listen(). Retry only that startup
    // race, never a Join or an RPC on an established session.
    for (int attempt = 0;; ++attempt) {
      if (!connect(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)))
        break;
      if (errno != ECONNREFUSED || attempt == 50)
        throw std::system_error(errno, std::generic_category(),
                                "connect metadata");
      usleep(2000);
    }
    ucred cred{};
    socklen_t len = sizeof(cred);
    if (getsockopt(fd_, SOL_SOCKET, SO_PEERCRED, &cred, &len) ||
        cred.uid != geteuid())
      throw std::runtime_error("untrusted metadata socket");
    auto piece = cfg.chunk_bytes();
    auto join = call(Join, pack({engine, fingerprint, std::to_string(rank),
                                 std::to_string(piece), protocol}) +
                               cfg.identity(), 1);
    pool_ = "shared-" + std::to_string(join.at(0).generation);
    if (rank >= 0) {
      plan_ = {cfg, cfg.private_for(rank), cfg.staging.explicit_budget,
               cfg.staging.mode};
      if (cfg.staging.needs_split_plan()) {
        plan_.private_bytes = join[0].lease;
        if (!plan_.private_bytes ||
            plan_.private_bytes > cfg.staging.private_bytes ||
            plan_.private_bytes % cfg.block_bytes)
          throw std::runtime_error("invalid page staging budget");
      }
      publication_ = std::make_unique<SharedTable>(join[0].stage, cfg.shards(),
                                                   cfg.capacity, fd_);
      completions_ = Descriptor{}.receive(fd_);
      if (setsockopt(completions_, SOL_SOCKET, SO_RCVTIMEO, &limit,
                     sizeof(limit)) ||
          setsockopt(completions_, SOL_SOCKET, SO_SNDTIMEO, &limit,
                     sizeof(limit)))
        throw std::system_error(errno, std::generic_category(),
                                "completion socket");
    }
  } catch (...) {
    if (completions_ >= 0) close(completions_);
    close(fd_);
    throw;
  }
}
Metadata::~Metadata() {
  if (completions_ >= 0) close(completions_);
  close(fd_);
}
void Metadata::invalidate() {
  // Replies have no request ID. After an ambiguous exchange neither channel
  // can safely be reused. Leave close to the destructor (concurrent senders).
  if (failed_.exchange(true)) return;
  shutdown(fd_, SHUT_RDWR);
  if (completions_ >= 0) shutdown(completions_, SHUT_RDWR);
}
std::vector<Ticket> Metadata::call(uint32_t op, const std::string& payload,
                                   size_t expected) {
  std::lock_guard lock(mutex_);
  if (failed_) throw std::runtime_error("metadata connection unusable");
  std::string packet(1, static_cast<char>(op));
  packet += payload;
  if (TEMP_FAILURE_RETRY(send(fd_, packet.data(), packet.size(),
                              MSG_NOSIGNAL)) != ssize_t(packet.size())) {
    invalidate();
    throw std::runtime_error("metadata send failed");
  }
  std::array<char, 1 + sizeof(Ticket) * max_keys> reply;
  // An io_uring task-work notification may interrupt a blocking RPC.
  // Retry only the receive, never replay a potentially successful operation.
  auto n = TEMP_FAILURE_RETRY(recv(fd_, reply.data(), reply.size(), MSG_TRUNC));
  if (n <= 0) {
    bool timeout = n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK);
    invalidate();
    throw std::runtime_error(timeout ? "metadata response timed out"
                                     : "metadata service disconnected");
  }
  if (n <= ssize_t(reply.size()) && reply[0] == 1 && n > 1)
    throw std::runtime_error(std::string(reply.data() + 1, n - 1));
  size_t bytes = n - 1;
  auto count = bytes / sizeof(Ticket);
  if (n > ssize_t(reply.size()) || reply[0] || bytes % sizeof(Ticket) ||
      (op == Lookup ? count > expected : count != expected)) {
    invalidate();
    throw std::runtime_error("invalid metadata response");
  }
  return decode({reply.data() + 1, bytes});
}
std::vector<Ticket> Metadata::request_keys(
    uint32_t op, const std::vector<std::string>& keys) {
  if (keys.empty()) return {};
  if (keys.size() <= max_keys) return call(op, pack(keys), keys.size());

  // A reservation changes the directory. Reject malformed later batches
  // before taking any write slots. Lookup leases can instead be cancelled.
  if (op == Reserve)
    for (const auto& key : keys) validate_key(key);
  std::vector<Ticket> result;
  result.reserve(keys.size());
  try {
    for (size_t i = 0; i < keys.size(); i += max_keys) {
      const size_t count = std::min(max_keys, keys.size() - i);
      auto batch = call(op, pack(keys.data() + i, count), count);
      result.insert(result.end(), batch.begin(), batch.end());
      // A short lookup ends the contiguous prefix, even if later keys hit.
      // Reserve always returns one ticket per key, including skipped writes.
      if (op == Lookup && batch.size() < count) break;
    }
  } catch (...) {
    if (op == Lookup && !failed_) {
      try {
        if (rank_ < 0)
          cancel(result);
        else
          release(result);
      } catch (...) {
        // Preserve the original failure if lease cleanup also fails.
        invalidate();
      }
    }
    throw;
  }
  return result;
}
size_t Metadata::probe(const std::vector<std::string>& keys) {
  size_t hits = 0;
  while (hits < keys.size()) {
    size_t n = std::min(max_keys, keys.size() - hits);
    auto count = call(Probe, pack(keys.data() + hits, n), 1).front().slot;
    if (count > n) throw std::runtime_error("invalid prefix length");
    hits += count;
    if (count != n) break;
  }
  return hits;
}
std::vector<Ticket> Metadata::acquire(const std::vector<std::string>& keys) {
  return request_keys(Lookup, keys);
}
std::vector<Ticket> Metadata::reserve(const std::vector<std::string>& keys) {
  return request_keys(Reserve, keys);
}
uint64_t Metadata::evictions() {
  return call(Evictions, {}, 1).at(0).generation;
}
void Metadata::commit_batch(const std::vector<Ticket>& tickets) {
  acknowledge(Commit, tickets);
}
void Metadata::read_done(const std::vector<Ticket>& tickets) {
  notify(ReadDone, tickets);
}
void Metadata::buffer_done(const std::vector<Ticket>& tickets) {
  notify(Release, tickets);
}
void Metadata::notify(char op, const std::vector<Ticket>& tickets) {
  // A scheduler step can complete several long prefixes together. Bound
  // each SOCK_SEQPACKET message, not the total number of completions.
  for (size_t i = 0; i < tickets.size(); i += max_keys) {
    size_t bytes = std::min(max_keys, tickets.size() - i) * sizeof(Ticket);
    iovec data[] = {{&op, 1}, {const_cast<Ticket*>(tickets.data() + i), bytes}};
    msghdr msg{};
    msg.msg_iov = data;
    msg.msg_iovlen = 2;
    auto sent = TEMP_FAILURE_RETRY(sendmsg(completions_, &msg, MSG_NOSIGNAL));
    if (sent == ssize_t(1 + bytes)) continue;
    int error = errno;
    invalidate();
    if (sent < 0)
      throw std::system_error(error, std::generic_category(),
                              "cannot send read completions");
    throw std::runtime_error("short read completion packet");
  }
}
void Metadata::flush() {
  // Multiple senders, but only a flush can consume a reply.
  std::lock_guard lock(mutex_);
  if (failed_) throw std::runtime_error("metadata connection unusable");
  char op = Flush, reply;
  if (TEMP_FAILURE_RETRY(send(completions_, &op, 1, MSG_NOSIGNAL)) != 1 ||
      TEMP_FAILURE_RETRY(recv(completions_, &reply, 1, MSG_TRUNC)) != 1 ||
      reply != op) {
    invalidate();
    throw std::runtime_error("metadata completion fence failed");
  }
}
void Metadata::acknowledge(uint32_t op, const std::vector<Ticket>& tickets) {
  for (size_t i = 0; i < tickets.size(); i += max_keys) {
    const size_t bytes = std::min(max_keys, tickets.size() - i) * sizeof(Ticket);
    call(op, {reinterpret_cast<const char*>(tickets.data() + i), bytes});
  }
}
void Metadata::release(const std::vector<Ticket>& t) {
  acknowledge(Release, t);
}
void Metadata::cancel(const std::vector<Ticket>& t) {
  acknowledge(Cancel, t);
}
}  // namespace ckv
