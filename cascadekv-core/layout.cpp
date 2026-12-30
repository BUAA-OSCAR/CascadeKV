// SPDX-License-Identifier: Apache-2.0
#include "ckv/layout.h"
#include "ckv/config.h"
#include <filesystem>

namespace ckv {
namespace {
constexpr uint64_t token_plane = KVLayout::tokens * KVLayout::element_bytes;

void read_model(KVLayout& kv, Config model) {
  // Hugging Face configs may serialize optional dimensions as null.
  auto defined = [&](const char* name) {
    json_object* value;
    return json_object_object_get_ex(model.obj, name, &value) && value;
  };
  if (defined("text_config"))
    model = {model.field("text_config", json_type_object)};
  kv.layers = model.number("num_hidden_layers", 65536);
  if (defined("kv_lora_rank")) {
    kv.latent_dim = model.number("kv_lora_rank", 65536);
    kv.rope_dim = model.number("qk_rope_head_dim", 65536);
    kv.format = KVLayout::Format::Mla;
    return;
  }
  const auto heads = model.number("num_attention_heads", 65536);
  kv.kv_heads = defined("num_key_value_heads")
                    ? model.number("num_key_value_heads", 65536)
                    : heads;
  if (heads % kv.ranks || heads % kv.kv_heads)
    throw std::invalid_argument(
        "attention heads must divide evenly across TP and KV heads");
  if (defined("head_dim")) {
    kv.head_dim = model.number("head_dim", 65536);
  } else {
    const auto hidden = model.number("hidden_size", 1 << 24);
    if (hidden % heads)
      throw std::invalid_argument("cannot infer head_dim from hidden_size");
    kv.head_dim = hidden / heads;
  }
  kv.format = KVLayout::Format::Pages;
}
}  // namespace

std::string KVLayout::shape_id() const {
  const auto dims =
      pages() ? std::to_string(kv_heads) + "x" + std::to_string(head_dim)
              : std::to_string(latent_dim) + "+" + std::to_string(rope_dim);
  return (pages() ? "page-bf16-" : "mla-bf16-") + std::to_string(layers) + "x" +
         dims;
}

// CUDA uses one fused MLA row, Ascend supplies the latent and RoPE planes.
void KVLayout::validate_view(bool mla, unsigned count, unsigned heads,
                             unsigned width, unsigned value_width) const {
  if (count != layers || mla != single_mla())
    throw std::invalid_argument(
        "KVCache layers or attention type differ from model_config");
  if (pages()) {
    const auto local = kv_heads / shards();
    if ((heads && heads != local) || width != row_bytes() ||
        (value_width && value_width != width))
      throw std::invalid_argument(
          "KVCache head geometry differs from model_config");
  } else if (width + value_width != row_bytes() ||
             (value_width && value_width != rope_dim * element_bytes)) {
    throw std::invalid_argument("MLA row geometry differs from model_config");
  }
}

void KVLayout::resolve_kv(Config cfg) {
  ranks = cfg.number("ranks", 64);
  if (!supported_tp(ranks))
    throw std::invalid_argument("CascadeKV requires TP 1, 2, 4 or 8");
  const std::filesystem::path path(cfg.text("model_config"));
  if (!path.is_absolute())
    throw std::invalid_argument(
        "model_config must be an absolute path to config.json");
  Json root(json_object_from_file(path.c_str()), json_object_put);
  if (!root || !json_object_is_type(root.get(), json_type_object))
    throw std::invalid_argument("cannot read model_config: " + path.string());
  read_model(*this, {root.get()});
  if (pages()) {
    if (kv_heads % shards() || ranks % shards())
      throw std::invalid_argument(
          "KV heads must split or replicate evenly across TP");
    block_bytes = token_plane * layers * 2 * (kv_heads / shards()) * head_dim;
  } else {
    block_bytes = token_plane * layers * (latent_dim + rope_dim);
  }
  if (block_bytes % 4096 || block_bytes > (1ull << 30))
    throw std::invalid_argument(
        "block_bytes must be a multiple of 4096 and at most 1 GiB");
}
}  // namespace ckv
