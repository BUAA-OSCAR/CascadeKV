// SPDX-License-Identifier: Apache-2.0
#include "index.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <thread>
#include <stdexcept>
#include <system_error>

namespace cascadekv {
CpuBarrier::CpuBarrier(const std::string& path, int ranks, bool owner)
    : path_(path), ranks_(ranks), owner_(owner) {
  if (ranks <= 0 || ranks > 64)
    throw std::invalid_argument("invalid barrier size");
  const size_t bytes = sizeof(uint64_t) * kReaders * ranks;
  int fd = open(
      path.c_str(),
      O_RDWR | O_NOFOLLOW | O_CLOEXEC | (owner ? O_CREAT | O_EXCL : 0), 0600);
  if (fd < 0)
    throw std::system_error(errno, std::generic_category(),
                            "open barrier " + path);
  struct stat st{};
  if ((owner && ftruncate(fd, bytes)) || fstat(fd, &st) ||
      st.st_size != static_cast<off_t>(bytes)) {
    close(fd);
    if (owner) unlink(path.c_str());
    throw std::runtime_error("inconsistent CascadeKV barrier size");
  }
  cells_ = static_cast<uint64_t*>(
      mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
  auto error = errno;
  close(fd);
  if (cells_ == MAP_FAILED) {
    if (owner) unlink(path.c_str());
    throw std::system_error(error, std::generic_category(), "map barrier");
  }
}
CpuBarrier::~CpuBarrier() {
  munmap(cells_, sizeof(uint64_t) * kReaders * ranks_);
  if (owner_) unlink(path_.c_str());
}
// Each ablation worker processes its own FIFO in the same order on all ranks.
// Monotone sequence numbers let a faster rank move to its next request.
void CpuBarrier::wait_cpu(int rank, int lane, uint64_t sequence) {
  using namespace std::chrono_literals;
  auto* row = cells_ + lane * ranks_;
  __atomic_store_n(row + rank, sequence, __ATOMIC_RELEASE);
  const auto until = std::chrono::steady_clock::now() + 30s;
  for (int i = 0; i < ranks_; ++i) {
    while (__atomic_load_n(row + i, __ATOMIC_ACQUIRE) < sequence) {
      if (std::chrono::steady_clock::now() >= until)
        throw std::runtime_error("CascadeKV CPU barrier timed out");
      std::this_thread::sleep_for(10us);
    }
  }
}

Index::Index(std::string path, int capacity, int ranks, int page, bool async,
             bool grouped, const std::string& profile,
             const std::string& socket, const std::string& fingerprint)
    : metadata_(socket, profile, path, fingerprint, -1, ranks, capacity),
      grouped_(grouped || async) {
  if (page < 16 || kBlock % page)
    throw std::invalid_argument("require a page divisor of 256 >= 16");
  per_ = kBlock / page;
  if (grouped) barrier_ = std::make_unique<CpuBarrier>(path, ranks, true);
}

int Index::lookup(const std::string& rid, const std::vector<std::string>& keys,
                  int tokens, int local) {
  if (tokens < 1 || local < 0 || local >= tokens || local % (kBlock / per_) ||
      int(keys.size()) < tokens / kBlock)
    throw std::invalid_argument("missing block hashes or invalid local prefix");
  drop(rid);
  Request req;
  req.keys.assign(keys.begin(), keys.begin() + tokens / kBlock);
  req.local = local;
  // Keys are vLLM's chained block digests, including the prefix and cache salt.
  req.tickets =
      metadata_.acquire({req.keys.begin() + local / kBlock, req.keys.end()});
  int end = (local / kBlock + int(req.tickets.size())) * kBlock;
  int n = req.external = std::max(0, std::min(tokens - 1, end) - local);
  if (!n) {
    metadata_.cancel(req.tickets);
    req.tickets.clear();
  }
  requests_.insert_or_assign(rid, std::move(req));
  return n;
}

Op Index::make(ckv::Ticket ticket, const Request& req, int block,
               int skip) const {
  Op op{ticket.generation, ticket.slot,   uint32_t(skip), {},
        ticket.lease,      ticket.flight, ticket.stage};
  if ((block + 1) * per_ > int(req.pages.size()))
    throw std::runtime_error("short vLLM block table");
  std::copy_n(req.pages.begin() + block * per_, per_, op.pages.begin());
  return op;
}
void Index::allocate(const std::string& rid, std::vector<uint32_t> pages,
                     int external) {
  auto& r = requests_.at(rid);
  if (external != r.external)
    throw std::runtime_error("unexpected external allocation");
  r.pages = std::move(pages);
  int block = r.local / kBlock;
  for (auto ticket : r.tickets) {
    plan_.reads.push_back(
        make(ticket, r, block, std::max(0, r.local - block * kBlock)));
    ++block;
  }
  if (grouped_ && !r.tickets.empty())
    plan_.groups.emplace_back(rid, r.tickets.size());
  // vLLM allocates again after the remote prefix arrives. At that point it
  // supplies the complete page table but no new external tokens.
  r.tickets.clear();
  r.external = 0;
}

void Index::extend(const std::string& rid, size_t first,
                   const std::vector<std::string>& keys) {
  auto& known = requests_.at(rid).keys;
  // Never assign an unconfirmed token (speculation or lookahead) a key.
  if (first <= known.size() && known.size() - first < keys.size())
    known.insert(known.end(), keys.begin() + (known.size() - first),
                 keys.end());
}

void Index::advance(const std::string& rid, const std::vector<uint32_t>& extra,
                    int computed, int scheduled) {
  auto& req = requests_.at(rid);
  req.pages.insert(req.pages.end(), extra.begin(), extra.end());
  int end = std::min(int(req.keys.size()), (computed + scheduled) / kBlock);
  int begin = computed / kBlock;
  if (begin >= end) return;
  auto reserved =
      metadata_.reserve({req.keys.begin() + begin, req.keys.begin() + end});
  for (int b = begin; b < end; ++b) {
    auto t = reserved.at(b - begin);
    if (t.generation) plan_.writes.push_back(make(t, req, b, 0));
  }
}
Plan Index::finish_step() {
  Plan result;
  std::swap(result, plan_);
  return result;
}
void Index::drop(const std::string& rid) {
  auto it = requests_.find(rid);
  if (it == requests_.end()) return;
  metadata_.cancel(it->second.tickets);
  requests_.erase(it);
}
}  // namespace cascadekv
