// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <filesystem>
#include <fstream>
#include <unistd.h>

// Synthetic model configs go through the same parser as real weights.
struct TestModel {
  std::filesystem::path path;
  TestModel() {
    auto name =
        (std::filesystem::temp_directory_path() / "ckv-config-XXXXXX").string();
    int fd = mkstemp(name.data());
    if (fd < 0) throw std::runtime_error("create test model config");
    close(fd);
    path = name;
  }
  ~TestModel() {
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
  }
  std::filesystem::path gqa(unsigned layers, unsigned heads,
                            unsigned dim) const {
    std::ofstream(path) << R"({"num_hidden_layers":)" << layers
                        << R"(,"num_attention_heads":)" << heads
                        << R"(,"head_dim":)" << dim << "}";
    return path;
  }
  std::filesystem::path mla(unsigned layers, unsigned latent,
                            unsigned rope) const {
    std::ofstream(path) << R"({"num_hidden_layers":)" << layers
                        << R"(,"kv_lora_rank":)" << latent
                        << R"(,"qk_rope_head_dim":)" << rope << "}";
    return path;
  }
};
