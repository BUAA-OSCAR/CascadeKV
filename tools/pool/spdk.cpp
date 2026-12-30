// SPDX-License-Identifier: Apache-2.0
#include "command.h"
#include "offline.h"
using namespace ckv;

void run_backend(Config config, const std::string& op, int argc, char** argv) {
  const bool maintenance = op == "audit" || op == "repair" || op == "reclaim";
  bool store_only =
      op == "mkfs" || op == "probe" || op == "list" || maintenance;
  auto cfg = store_only ? store_profile(config)
                        : Profile::from_config(config, nullptr);
  using Action = Profile::Action;
  if (op == "probe" && argc == 3) {
    cfg.action = Action::Probe;
    auto dev = open_pool_device(cfg, PoolMode::Inspect);
    return;
  }
  if (maintenance) {
    require_command(argc == (op == "audit"    ? 3
                             : op == "repair" ? 4
                                              : 5),
                    "invalid store check arguments");
    if (argc > 3) cfg.confirm_store = argv[3];
    if (op == "reclaim") {
      cfg.confirm_orphans = std::stoull(argv[4]);
      require_command(
          cfg.confirm_orphans && std::to_string(cfg.confirm_orphans) == argv[4],
          "confirm the exact positive orphan count");
    }
    cfg.action = op == "audit"    ? Action::Audit
                 : op == "repair" ? Action::Repair
                                  : Action::Reclaim;
    auto dev = open_pool_device(
        cfg, op == "audit" ? PoolMode::Inspect : PoolMode::Import);
    return;
  }
  if (argc == 3 && (op == "mkfs" || op == "list" || op == "create")) {
    cfg.action = op == "mkfs"   ? Action::Format
                 : op == "list" ? Action::List
                                : Action::Create;
    auto dev = open_pool_device(
        cfg, op == "list" ? PoolMode::Inspect : PoolMode::Import);
    return;
  }
  if (argc == 4 && op == "delete") {
    require_command(cfg.pool_name == argv[3], "invalid pool deletion");
    cfg.action = Action::Delete;
    auto dev = open_pool_device(cfg, PoolMode::Import);
    return;
  }
  if (op == "check") cfg.action = Action::Check;
  run_common(cfg, op, argc, argv);
}
