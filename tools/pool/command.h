// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ckv/config.h"
#include "transfer.h"
#include <stdexcept>

inline void require_command(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}
void run_backend(ckv::Config, const std::string&, int, char**);
void run_common(ckv::Profile&, const std::string&, int, char**);
