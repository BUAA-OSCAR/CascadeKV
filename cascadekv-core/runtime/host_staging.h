// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "backend.h"
#include "ckv/shard.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <mutex>
#include <unordered_map>

namespace cascadekv {
// Worker-local mappings of the directory's host windows. Each restore
// resolves its source and pin lifetime once per block, before chunking.
class HostStaging {
  using Mode = ckv::ReadMode;
  ckv::Metadata* metadata = nullptr;
  ckv_io_t* client = nullptr;
  ckv::KVLayout kv;
  Mode mode = Mode::Fixed;
  uint32_t rank = 0;
  int device_id = 0;
  uint64_t bytes = 0;
  ckv_split_ops split;
  void* shared_base = nullptr;
  void* write_base = nullptr;
  uint64_t shared_bytes = 0, write_bytes = 0;
  struct SplitPin {
    void* addr = nullptr;
    size_t users = 0;
  };
  // Keep map through unmap serialized for one extent, not for all readers.
  struct SplitShard {
    std::mutex mutex;
    std::unordered_map<uint64_t, SplitPin> pins;
  };
  std::array<SplitShard, 16> splits;
  SplitShard& shard(uint64_t ref) {
    return splits[kv.physical(ref) % splits.size()];
  }
  // The metadata lease owns the shared pages. This process only owns its
  // device registration. Concurrent restores of a prefix share that pin.
  Region borrow_split(uint64_t ref) {
    auto& s = shard(ref);
    std::lock_guard lock(s.mutex);
    // Allocate the entry before acquiring resources that need rollback.
    auto [it, inserted] = s.pins.try_emplace(ref);
    auto& pin = it->second;
    if (inserted) {
      try {
        check(device::select(device_id), "select read device");
        check(split.map(client, ref, &pin.addr), "map shared read");
        check(device::pin(pin.addr, kv.disk_bytes()), "pin shared read");
      } catch (...) {
        if (pin.addr) split.unmap(client, ref);
        s.pins.erase(it);
        throw;
      }
    }
    ++pin.users;
    auto range = ckv::shard_range(kv, rank, ref, 0, bytes);
    return {uintptr_t(pin.addr) + range.source, CKV_SPLIT_REGION, 0};
  }
  void return_split(uint64_t ref) {
    auto& s = shard(ref);
    std::lock_guard lock(s.mutex);
    auto& pin = s.pins.at(ref);
    if (pin.users > 1) {
      --pin.users;
      return;
    }
    check(device::select(device_id), "select read device");
    check(device::unpin(pin.addr), "unpin shared read");
    s.pins.erase(ref);
    check(split.unmap(client, ref), "unmap shared read");
  }

  Region read_window(uint64_t flight, uint64_t id) const {
    const auto range = ckv::shard_range(kv, rank, id, 0, bytes);
    const auto offset =
        ckv::read_slot(mode, flight) * kv.disk_bytes() + range.source;
    if (!kv.shared_read(id) || offset + range.length > shared_bytes)
      throw std::runtime_error("invalid shared read");
    return {uintptr_t(shared_base) + offset, flight, offset};
  }

 public:
  void init(const Geometry& g, ckv::Metadata& owner, ckv_io_t* io,
            const ckv_layout& m) {
    metadata = &owner;
    client = io;
    kv = owner.plan().kv;
    mode = owner.plan().mode;
    bytes = kv.block_bytes;
    rank = g.rank;
    device_id = g.device;
    split = m.split;
    if (m.write_bytes) {
      check(device::pin(m.write_base, m.write_bytes), "pin shared writes");
      write_base = m.write_base;
      write_bytes = m.write_bytes;
    }
    if (m.shared_bytes) {
      check(device::pin(m.shared_base, m.shared_bytes), "pin shared reads");
      shared_base = m.shared_base;
      shared_bytes = m.shared_bytes;
    }
  }
  void unpin() {
    for (auto& s : splits)
      for (auto& pin : s.pins) device::unpin(pin.second.addr);
    if (write_base) device::unpin(write_base);
    if (shared_base) device::unpin(shared_base);
  }

  uint64_t extent(const Op& op) const {
    return metadata->extent(op.slot, op.version);
  }
  Region window(const Op& op) const {
    auto shard = (op.stage - 1) * kv.shards() + kv.shard(rank);
    if (op.flight || shard >= write_bytes / bytes)
      throw std::runtime_error("invalid shared staging window");
    auto offset = shard * bytes;
    return {uintptr_t(write_base) + offset, CKV_WRITE_REGION, offset};
  }

  static size_t private_slots(const Op* ops, size_t count) {
    return std::count_if(ops, ops + count,
                         [](const Op& op) { return !op.stage && !op.flight; });
  }
  size_t read_slots(const Op* ops, size_t count) const {
    if (mode == Mode::Pooled) return 0;
    if (mode != Mode::Mapped) return private_slots(ops, count);
    return std::count_if(ops, ops + count, [&](const Op& op) {
      return !op.stage && !kv.shared_read(extent(op));
    });
  }
  bool windowed(const std::vector<Op>& ops, size_t slots, bool async) const {
    return mode != Mode::Pooled && ops.size() > slots &&
           (!async || read_slots(ops.data(), ops.size()) > slots);
  }

  Input prepare(const Op& op, size_t index, uint64_t chunk) {
    if (!op.lease) throw std::runtime_error("missing read lease");
    Input in{op.stage ? 0 : extent(op), bytes, index * kBlock, kBlock, op.skip};
    in.chunk_bytes = chunk;
    if (op.stage) {
      in.window = window(op);
      return in;
    }
    if (op.flight) {
      in.window = read_window(op.flight, in.block_id);
      if (mode == Mode::Pooled) return in;
    } else if (mode == Mode::Mapped && kv.shared_read(in.block_id)) {
      in.window = borrow_split(in.block_id);
      return in;
    }
    // Fixed windows have a separate host pin. Mapped and pooled reads
    // retain the SSD pin until all GPU copies complete.
    in.disk_pin = {op.version, op.lease, op.slot};
    return in;
  }

  void finish(const Op* ops, const Op* end, const std::vector<Input>& inputs) {
    std::vector<ckv::Ticket> tickets;
    for (size_t k = 0; k < inputs.size(); ++k) {
      const auto& in = inputs[k];
      if (!in.window.host) continue;
      if (in.window.ref == CKV_SPLIT_REGION) {
        try {
          return_split(in.block_id);
        } catch (...) {
          cancel(ops, end, inputs, ops + k);
          throw;
        }
      }
      tickets.push_back({ops[k].version, ops[k].lease, ops[k].slot});
    }
    metadata->buffer_done(tickets);
  }

  // Keep the lease on an unsafe mapping. Earlier splits have already been
  // unpinned, but their leases and all later windows still need release.
  void cancel(const Op* ops, const Op* end, const std::vector<Input>& inputs,
              const Op* failed = nullptr) noexcept {
    std::vector<ckv::Ticket> tickets;
    for (auto* op = ops; op != end; ++op) {
      if (op == failed || !op->lease || op->slot >= kv.capacity) continue;
      const size_t k = op - ops;
      try {
        if ((!failed || op > failed) && k < inputs.size() &&
            inputs[k].window.ref == CKV_SPLIT_REGION)
          return_split(inputs[k].block_id);
        tickets.push_back({op->version, op->lease, op->slot});
      } catch (...) {
        std::fprintf(stderr,
                     "CKV_ERROR restore cleanup failed, retaining slot %u\n",
                     op->slot);
      }
    }
    try {
      metadata->release(tickets);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "CKV_ERROR cancelling restore: %s\n", e.what());
    } catch (...) {
      std::fprintf(stderr, "CKV_ERROR cancelling restore\n");
    }
  }
};
}  // namespace cascadekv
