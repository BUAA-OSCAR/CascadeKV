// SPDX-License-Identifier: Apache-2.0
#include "command.h"
#include <cstdio>
using namespace ckv;

void run_backend(Config config, const std::string& op, int argc, char** argv) {
  auto cfg = Profile::from_config(config, nullptr);
  if (argc == 3 && op == "create") {
    auto dev = open_pool_device(cfg, PoolMode::Create);
    require_command(pristine(*dev), "pool initialization failed");
    std::printf("created %s capacity=%u\n", cfg.shape_id().c_str(),
                cfg.capacity);
    return;
  }
  run_common(cfg, op, argc, argv);
}
