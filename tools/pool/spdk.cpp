// SPDX-License-Identifier: Apache-2.0
#include "command.h"
#include "member.h"
#include "offline.h"
#include <algorithm>

using namespace ckv;

namespace {
void protect_store(const Profile& cfg, const char* path) {
  Json json(json_object_from_file(path), json_object_put);
  require_command(json && json_object_is_type(json.get(), json_type_object),
                  "bad protected profile");
  auto other = store_profile({json.get()});
  // Both zero and one MiB refer to the first usable stripe.
  const auto begin = member::start(cfg), start = member::start(other);
  for (size_t i = 0; i < other.devices.size(); ++i) {
    auto it = std::find(cfg.devices.begin(), cfg.devices.end(), other.devices[i]);
    if (it == cfg.devices.end()) continue;
    auto end = cfg.auto_store ? UINT64_MAX
                              : begin + member::length(cfg, it - cfg.devices.begin());
    auto last = other.auto_store ? UINT64_MAX : start + member::length(other, i);
    require_command(!member::overlap(begin, end, start, last),
                    "range overlaps protected store");
  }
}

void format_options(Profile& cfg, int argc, char** argv) {
  for (int i = 3; i < argc; ++i) {
    std::string flag(argv[i]);
    if (flag == "--force")
      cfg.force_format = true;
    else if (flag == "--init-device")
      cfg.init_device = true;
    else if (flag == "--check-zero")
      cfg.check_zero = true;
    else if (flag == "--discard")
      cfg.discard = true;
    else if (flag == "--confirm-store" && i + 1 < argc && cfg.confirm_store.empty())
      cfg.confirm_store = argv[++i];
    else if (flag == "--protect" && i + 1 < argc)
      protect_store(cfg, argv[++i]);
    else
      throw std::invalid_argument("unknown mkfs flag");
  }
  require_command(!cfg.force_format || (!cfg.init_device && !cfg.check_zero),
                  "--force cannot be combined with --init-device or --check-zero");
  require_command(cfg.force_format ? cfg.confirm_store.size() == 32
                                   : cfg.confirm_store.empty(),
                  "--force requires --confirm-store UUID and vice versa");
}
}  // namespace

void run_backend(Config config, const std::string& op, int argc, char** argv) {
  const bool maintenance = op == "audit" || op == "repair" || op == "reclaim";
  const bool members = op == "members" || op == "repair-members";
  const bool format = op == "mkfs" || op == "probe";
  const bool store_only = format || members || maintenance || op == "list";
  auto cfg = store_only ? store_profile(config)
                        : Profile::from_config(config, nullptr);
  using Action = Profile::Action;
  if (members) {
    const bool repair = op == "repair-members";
    require_command(argc == (repair ? 4 : 3), "invalid member check arguments");
    if (repair) {
      cfg.confirm_store = argv[3];
      require_command(cfg.confirm_store.size() == 32, "expected store UUID");
    }
    cfg.action = Action::Members;
    auto dev = open_pool_device(cfg, repair ? PoolMode::Import : PoolMode::Inspect);
    return;
  }
  if (format) {
    format_options(cfg, argc, argv);
    cfg.action = op == "probe" ? Action::Probe : Action::Format;
    auto dev = open_pool_device(
        cfg, op == "probe" ? PoolMode::Inspect : PoolMode::Import);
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
  if (argc == 3 && (op == "list" || op == "create")) {
    cfg.action = op == "list" ? Action::List : Action::Create;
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
