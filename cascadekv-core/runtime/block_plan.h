// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/metadata.h"
#include <algorithm>
#include <array>
#include <string>
#include <utility>

namespace cascadekv {
constexpr int kBlock = ckv::KVLayout::tokens;
struct Op {
  uint64_t version;
  uint32_t slot, skip;
  std::array<uint32_t, 16> pages;
  uint64_t lease = 0, flight = 0, stage = 0;
};
using ReadGroup =
    std::pair<std::string, size_t>;  // Request id and block count.

// Bind a storage lease to local device pages. No scheduler/request state.
inline Op bind_pages(ckv::Ticket ticket, const uint32_t* pages, int count,
                     uint32_t skip = 0) {
  Op op{ticket.generation, ticket.slot,   skip,        {},
        ticket.lease,      ticket.flight, ticket.stage};
  std::copy_n(pages, count, op.pages.begin());
  return op;
}
}  // namespace cascadekv
