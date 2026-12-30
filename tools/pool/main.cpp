// SPDX-License-Identifier: Apache-2.0
#include "command.h"
#include <cstdio>
using namespace ckv;

void run_common(Profile& cfg, const std::string& op, int argc, char** argv) {
  if (argc == 3 && (op == "info" || op == "check")) {
    inspect_pool(cfg, op == "check");
    return;
  }
  require_command(argc == 5, "invalid pool command");
  pool_operation(cfg, op, std::stoi(argv[3]), std::stoi(argv[4]));
}

int main(int argc, char** argv) try {
  require_command(argc == 3 || argc == 4 || argc == 5,
                  "use the ckv-pool frontend");
  std::string op(argv[1]);
  Json json(json_object_from_file(argv[2]), json_object_put);
  require_command(json && json_object_is_type(json.get(), json_type_object),
                  "bad profile");
  run_backend({json.get()}, op, argc, argv);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "ckv-pool: %s\n", e.what());
  return 1;
}
