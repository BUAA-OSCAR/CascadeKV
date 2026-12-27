// SPDX-License-Identifier: Apache-2.0
#include "../calibration.h"
#include "ckv/profile.h"
#include <unistd.h>

namespace ckv {
void offline_probe(Profile& cfg, const calibration::Options& options);
}

int main(int argc, char** argv) try {
  using namespace ckv;
  auto start = calibration::Clock::now();
  if (argc < 2 || std::string(argv[1]) == "--help") {
    std::fprintf(stderr,
        "Usage: ckv-calibrate [--create-blobstore] INPUT.json [--gpu 0] "
        "[--rounds 5] [--threshold 0.95] [--control-kib N]\n"
        "Requires exclusive access. --create-blobstore checks only the SPDK "
        "signature and may overwrite other data.\n"
        "Redirect stdout to a NEW profile, never over the input.\n");
    return argc < 2 ? 2 : 0;
  }
  const bool create = std::string(argv[1]) == "--create-blobstore";
  if (create) { --argc; ++argv; }
  if (argc < 2 || argv[1][0] == '-')
    throw std::invalid_argument("expected SPDK input profile, see --help");
  auto opts = calibration::options(argc, argv);
  Json root(json_object_from_file(argv[1]), json_object_put);
  if (!root || !json_object_is_type(root.get(), json_type_object))
    throw std::invalid_argument("invalid SPDK input profile");
  Config io{root.get()};
  if (io.has("io")) io = {io.field("io", json_type_object)};
  auto cfg = Profile::from_config(io, nullptr, false);
  cfg.create_blobstore = create;
  // DPDK/SPDK may log to stdout. Only emit JSON after it shuts down.
  int output = dup(STDOUT_FILENO);
  if (output < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
    throw std::runtime_error("cannot redirect SPDK diagnostics");
  offline_probe(cfg, opts);
  if (std::fflush(stdout) || dup2(output, STDOUT_FILENO) < 0)
    throw std::runtime_error("cannot restore stdout");
  close(output);
  calibration::output(root.get(), io.obj, cfg.block_bytes, cfg.sizing, start);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "ckv-calibrate: %s\n", e.what());
  return 1;
}
