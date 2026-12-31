# SPDX-License-Identifier: Apache-2.0
"""Iluvatar vLLM 0.11.2 stores K and V as per-layer, head-major pages."""

import torch

from . import _cascadekv as native
from .cuda import DeviceAdapter as CudaAdapter


class DeviceAdapter(CudaAdapter):
    @staticmethod
    def check_worker_backend():
        if not torch.cuda.is_available() or (
            "iluvatar" not in torch.cuda.get_device_name().lower()
        ):
            raise RuntimeError("CascadeKV COREX requires an Iluvatar PyTorch worker")

    @property
    def prefer_cross_layer_blocks(self):
        return False

    @property
    def layout_tag(self):
        # The vendor FlashAttention backend returns contiguous [B,H,P,D]
        # planes for its default layout. Never mix them with NHD pools.
        return ("corex-hnd-v1", self._ranks)

    def register_kv_caches(self, kv_caches):
        # The COREX fork passes the scale buffers alongside the cache.
        if isinstance(kv_caches, tuple):
            kv_caches, scales = kv_caches
            if scales:
                raise ValueError("Scaled KV caches are not supported")
        if self._mla:
            return super().register_kv_caches(kv_caches)
        tensors = list(kv_caches.values())
        if not tensors or tensors[0].ndim != 5:
            raise ValueError("Expected COREX [2, blocks, heads, page, dim] KV tensors")
        shape = tensors[0].shape
        pair, blocks, heads, page, dim = shape
        if pair != 2 or page != self._page or any(
            t.shape != shape or not t.is_contiguous() for t in tensors
        ):
            raise ValueError(f"Unsupported COREX KV geometry or strides: {shape}")
        planes = [plane for tensor in tensors for plane in tensor.unbind(0)]
        self._register(
            planes, len(tensors), blocks, page, heads * dim * tensors[0].element_size(),
            heads=heads,
            layout=native.DeviceLayout.SEPARATE_KV,
        )
