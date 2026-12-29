// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "model_fixture.h"
#include "index.h"
#include <sys/wait.h>
#include <unistd.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>

// Each case gets a fresh service with the production wire protocol and snapshot code.
struct TestPool {
  inline static const char* executable = nullptr;
  std::string root, cfg, socket;
  int capacity, ranks;
  TestModel model;
  pid_t child = -1;
  TestPool(int capacity, int ranks, bool mla = false, bool batch_dma = false)
      : capacity(capacity), ranks(ranks) {
    auto dir =
        (std::filesystem::temp_directory_path() / "ckv-test-XXXXXX").string();
    if (!mkdtemp(dir.data())) throw std::runtime_error("test directory");
    root = dir;
    cfg = root + "/io.json";
    socket = root + "/meta";
    std::ofstream(cfg)
        << R"({"allow_raw_nvme":true,"pool_name":"test","devices":["ffff:ff:1f.7"],"cores":[0)"
        << (ranks == 2 ? ",1" : "") << R"(],"snapshot_core":2,"ranks":)"
        << ranks << R"(,"capacity":)" << capacity
        << R"(,"offset_mib":1,"shm_id":1,"read_priority":true,"model_config":)"
        << (mla ? model.mla(32, 448, 64) : model.gqa(16, 4 * ranks, 128))
        << (batch_dma ? R"(,"mla_batch_dma":true)" : "") << R"(})";
    child = fork();
    if (!child) {
      execl(executable, executable, cfg.c_str(), socket.c_str(), nullptr);
      _exit(1);
    }
    if (child < 0)
      throw std::runtime_error("cannot start test metadata service");
    for (int i = 0; i < 500 && access(socket.c_str(), F_OK); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  ~TestPool() {
    kill(child, SIGTERM);
    waitpid(child, nullptr, 0);
    std::filesystem::remove_all(root);
  }
  ckv::Metadata client(const std::string& engine, int rank) const {
    return {socket, cfg, engine, "test", rank, ranks, capacity};
  }
  static ckv::Ticket ticket(const cascadekv::Op& op) {
    return {op.version, op.lease, op.slot};
  }
};
