// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/chunk_sizing.h"
#include <json-c/json.h>
#include <memory>

namespace ckv {
using Json = std::unique_ptr<json_object, decltype(&json_object_put)>;
struct Config {
  json_object* obj;
  bool has(const char* key) const {
    return json_object_object_get_ex(obj, key, nullptr);
  }
  json_object* field(const char* key, json_type type) const;
  int64_t number(const char* key, int64_t max, int64_t min = 1) const;
  bool flag(const char* key) const {
    return json_object_get_boolean(field(key, json_type_boolean));
  }
  const char* text(const char* key) const {
    return json_object_get_string(field(key, json_type_string));
  }
  uint32_t capacity_blocks(uint64_t logical_bytes) const;
  bool has_chunk_measurements() const;
  ChunkSizingInputs sizing(uint64_t members, uint64_t stripe_kib) const;
};
}  // namespace ckv
