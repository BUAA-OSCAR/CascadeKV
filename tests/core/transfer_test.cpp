// SPDX-License-Identifier: Apache-2.0
// Host-only lane checks. Use a link-time substitute for polling, no devices.
#include "transfer.h"

#include <cerrno>
#include <cstdio>

struct ckv_io {
  int polls = 0;
};

extern "C" int ckv_poll(ckv_io_t* client, ckv_result* results, uint32_t limit,
                        WritePressure) {
  if (limit != CKV_IO_BURST) return -EINVAL;
  if (client->polls++) return -EIO;
  results[0] = {13, 0, 4096};
  results[1] = {14, -EIO, 0};
  return 2;
}

#define CHECK(expr)                                \
  do {                                             \
    if (!(expr)) {                                 \
      std::fprintf(stderr, "Failed: %s\n", #expr); \
      return 1;                                    \
    }                                              \
  } while (false)

int main() {
  using namespace cascadekv;
  ckv_io client;
  Region slots[] = {{0, 1, 0}, {0, 1, 4096}};
  CHECK(!cascadekv_lane_create(nullptr, slots, 2, 4));
  CHECK(!cascadekv_lane_create(&client, slots, 2, 0));
  CHECK(!cascadekv_lane_create(&client, slots, 2, CKV_MAX_INFLIGHT + 1));
  auto* lane = cascadekv_lane_create(&client, slots, 2, 4);
  CHECK(lane && !cascadekv_lane_busy(lane));
  int a = cascadekv_lane_slot(lane, -1);
  int b = cascadekv_lane_slot(lane, -1);
  CHECK(a >= 0 && b >= 0 && a != b);
  CHECK(cascadekv_lane_slot(lane, -1) == -1);
  CHECK(cascadekv_lane_slot(lane, a) == a);
  CHECK(cascadekv_lane_slot(lane, a) == -1);
  CHECK(cascadekv_lane_slot(lane, b) == b);

  ckv_result other[CKV_IO_BURST]{};
  CHECK(cascadekv_lane_drive(lane, other, 0) == 2);
  CHECK(other[0].request_id == 13 && other[0].completed_bytes == 4096);
  CHECK(other[1].request_id == 14 && other[1].status == -EIO);
  CHECK(cascadekv_lane_drive(lane, other, 0) == -EIO);
  CHECK(cascadekv_lane_peak_reads(lane) == 0);
  cascadekv_lane_destroy(lane);
  return 0;
}
