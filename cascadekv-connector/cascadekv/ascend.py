# SPDX-License-Identifier: Apache-2.0
import torch


class DeviceAdapter:
    layout_tag = ("ascend-split-kv-v1",)
    prefer_cross_layer_blocks = False
    early_export = False
    _layers = ()

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config):
        return None

    def register_kv_caches(self, kv_caches):
        import torch_npu

        layers = [kv_caches[name] for name in sorted(kv_caches)]

        # vLLM-Ascend 0.18 supplies (K, V) for GQA and (latent, RoPE)
        # for MLA. Both use contiguous [block, token, head, dimension].
        if not layers or any(
            not isinstance(pair, (tuple, list)) or len(pair) != 2 for pair in layers
        ):
            raise ValueError("Expected two Ascend KV tensors per layer")
        key, value = layers[0]
        if (
            key.ndim != 4
            or value.ndim != 4
            or key.shape[:2] != value.shape[:2]
            or (not self._mla and key.shape != value.shape)
            or any(
                k.shape != key.shape
                or v.shape != value.shape
                or k.dtype != key.dtype
                or v.dtype != key.dtype
                for k, v in layers
            )
        ):
            raise ValueError("Expected uniform unquantized Ascend KV tensors")
        blocks, page = key.shape[:2]
        pools = [t for pair in layers for t in pair]
        # Logical contiguity alone does not exclude blocked formats such as NZ.
        if any(
            t.device.type != "npu" or torch_npu.get_npu_format(t) not in (0, 2)
            for t in pools
        ):
            raise ValueError("Expected Ascend KV tensors in NCHW or ND format")
        widths = [t.shape[2] * t.shape[3] * t.element_size() for t in (key, value)]
        self._register(pools, len(layers), blocks, page, *widths, heads=key.shape[2])

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass  # Separate K/V planes are gathered together after forward.

    def wait_for_save(self):
        plan = self._get_connector_metadata()
        if plan.writes:
            # Fetching npu_stream flushes torch_npu's host submission queue.
            # Enqueue the snapshot after KV writes on that same stream.
            self._worker.save(plan.writes, torch.npu.current_stream().npu_stream)
