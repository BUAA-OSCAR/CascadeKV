// SPDX-License-Identifier: Apache-2.0
#include "transfer.h"
#include "storage/config.h"
#ifdef CKV_POOL_SPDK
#include "offline.h"
#endif
#include <cstdio>
#include <stdexcept>
using namespace ckv;
static void require(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}
int main(int argc, char** argv) try {
  require(argc == 3 || argc == 4 || argc == 5, "use the ckv-pool frontend");
  std::string op(argv[1]);
  Json json(json_object_from_file(argv[2]), json_object_put);
  require(json && json_object_is_type(json.get(), json_type_object),
          "bad profile");
#ifdef CKV_POOL_SPDK
  const bool maintenance = op == "audit" || op == "repair" || op == "reclaim";
  bool store_only =
      op == "mkfs" || op == "probe" || op == "list" || maintenance;
  auto cfg = store_only ? store_profile({json.get()})
                        : Profile::from_config({json.get()}, nullptr);
  using Action = Profile::Action;
  if (op == "probe" && argc == 3) {
    cfg.action = Action::Probe;
    auto dev = open_pool_device(cfg, PoolMode::Inspect);
    return 0;
  }
  if (maintenance) {
    require(argc == (op == "audit"    ? 3
                     : op == "repair" ? 4
                                      : 5),
            "invalid store check arguments");
    if (argc > 3) cfg.confirm_store = argv[3];
    if (op == "reclaim") {
      cfg.confirm_orphans = std::stoull(argv[4]);
      require(
          cfg.confirm_orphans && std::to_string(cfg.confirm_orphans) == argv[4],
          "confirm the exact positive orphan count");
    }
    cfg.action = op == "audit"    ? Action::Audit
                 : op == "repair" ? Action::Repair
                                  : Action::Reclaim;
    auto dev = open_pool_device(
        cfg, op == "audit" ? PoolMode::Inspect : PoolMode::Import);
    return 0;
  }
  if (argc == 3 &&
      (op == "mkfs" || op == "list" || (op == "create" && cfg.named_store()))) {
    require(cfg.named_store(), "expected named SPDK store");
    cfg.action = op == "mkfs"   ? Action::Format
                 : op == "list" ? Action::List
                                : Action::Create;
    auto dev = open_pool_device(
        cfg, op == "list" ? PoolMode::Inspect : PoolMode::Import);
    return 0;
  }
  if (argc == 4 && op == "delete") {
    require(cfg.named_store() && cfg.pool_name == argv[3], "invalid pool deletion");
    cfg.action = Action::Delete;
    auto dev = open_pool_device(cfg, PoolMode::Import);
    return 0;
  }
  if (op == "check" && cfg.named_store()) cfg.action = Action::Check;
  require(!(cfg.named_store() && op == "create-blobstore"),
          "use mkfs for named stores");
#else
  auto cfg = Profile::from_config({json.get()}, nullptr);
#endif
  if (argc == 3 && (op == "info" || op == "check")) {
    inspect_pool(cfg, op == "check");
  } else if (argc == 3 && op == CKV_CREATE_COMMAND) {
    auto dev = open_pool_device(cfg, PoolMode::Create);
    require(pristine(*dev), "pool initialization failed");
    std::printf("created %s capacity=%u\n", cfg.shape_id().c_str(),
                cfg.capacity);
  } else {
    require(argc == 5, "invalid command or missing explicit create flag");
    pool_operation(cfg, op, std::stoi(argv[3]), std::stoi(argv[4]));
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "ckv-pool: %s\n", e.what());
  return 1;
}
