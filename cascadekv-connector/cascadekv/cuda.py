# SPDX-License-Identifier: Apache-2.0
import torch


class DeviceAdapter:
    layout_tag = ()
    early_export = True

    def _init_export(self, worker, stage, model, layers):
        self._export = None
        self._remaining = None
        self._early = False
        self._layers = ()
        if worker and stage in ("cc_scheduler", "full") and model.enforce_eager:
            self._layers = tuple(layers)

    @property
    def prefer_cross_layer_blocks(self):
        return not self._mla

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config):
        return None if vllm_config.model_config.use_mla else "NHD"

    def register_cross_layers_kv_cache(self, kv_cache, attn_backend):
        order = attn_backend.get_kv_cache_stride_order(
            include_num_layers_dimension=True
        )
        if tuple(order) != (2, 0, 1, 3, 4, 5) or kv_cache.shape[2] != 2:
            raise ValueError("Expected a FlashAttention NHD cross-layer pool")
        blocks, layers, _, page, heads, dim = kv_cache.shape
        if self._portable and (
            kv_cache.dtype != torch.bfloat16 or layers != 48
            or heads * self._ranks != 8 or dim != 128
        ):
            raise ValueError("Expected consecutive BF16 Qwen KV heads")
        self._register(
            [kv_cache], layers, blocks, page, heads * dim * kv_cache.element_size()
        )

    def register_kv_caches(self, kv_caches):
        pools = list(kv_caches.values())
        if not self._mla or len(pools) < 2 or pools[0].ndim != 3:
            raise ValueError("Expected uniform MLA tensors or a cross-layer NHD pool")
        if any(t.shape != pools[0].shape or t.dtype != pools[0].dtype for t in pools):
            raise ValueError("MLA layers must have uniform shape and dtype")
        blocks, page, dim = pools[0].shape
        if self._portable and (
            pools[0].dtype != torch.bfloat16 or len(pools) != 27 or dim != 576
        ):
            raise ValueError("Expected BF16 DeepSeek-V2-Lite latent vectors")
        self._register(pools, len(pools), blocks, page, dim * pools[0].element_size())

    def _open_export(self, device, layers):
        if self._layers and len(self._layers) == layers:
            self._export = torch.cuda.Stream(device=device)

    def _prepare_save(self, writes):
        self._remaining = set(self._layers) if writes and self._export else None
        self._early = False

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        # Every KV layer is immutable for this step after its attention op.
        # Export while the final MLP runs. Skipped hooks use wait_for_save.
        if not self._remaining:
            return
        self._remaining.discard(layer_name)
        if not self._remaining:
            self._export.wait_stream(torch.cuda.current_stream())
            plan = self._get_connector_metadata()
            self._worker.save(plan.writes, self._export.cuda_stream)
            self._early = True

    def wait_for_save(self):
        if self._early:
            torch.cuda.current_stream().wait_stream(self._export)
            self._early = False
            return
        plan = self._get_connector_metadata()
        if plan.writes:
            self._worker.save(plan.writes, torch.cuda.current_stream().cuda_stream)
