# SPDX-License-Identifier: Apache-2.0
"""Translate vLLM V1 scheduler and worker calls into native operations."""

from dataclasses import dataclass
from hashlib import sha256
from os import getenv, getuid

import torch
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)

from . import _cascadekv as native

if native.BACKEND == "ascend":
    from .ascend import DeviceAdapter
elif native.BACKEND == "hip":
    from .hip import DeviceAdapter
elif native.BACKEND == "corex":
    from .corex import DeviceAdapter
elif native.BACKEND == "cuda":
    from .cuda import DeviceAdapter
else:
    raise RuntimeError(f"Unknown CascadeKV backend: {native.BACKEND}")


def _check_worker_backend():
    check = getattr(DeviceAdapter, "check_worker_backend", None)
    if check is not None:
        return check()
    if native.BACKEND not in ("cuda", "hip"):
        return
    # ROCm also exposes torch.cuda and uses the "cuda" device type.
    if torch.version.hip:
        backend = "hip"
    elif torch.version.cuda:
        backend = "cuda"
    else:
        backend = "neither CUDA nor HIP"
    if backend != native.BACKEND:
        raise RuntimeError(
            f"CascadeKV was built for {native.BACKEND}, but PyTorch uses {backend}. "
            "Install matching CascadeKV and PyTorch builds."
        )


@dataclass
class TransferPlan(KVConnectorMetadata):
    reads: bytes
    writes: bytes
    groups: list[tuple[str, int]]


class CascadeKVConnector(DeviceAdapter, KVConnectorBase_V1):
    """Single-node tensor-parallel connector. The engine owns the device pages."""

    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config, role, kv_cache_config)
        if role == KVConnectorRole.WORKER:
            _check_worker_backend()
        parallel = vllm_config.parallel_config
        if parallel.pipeline_parallel_size != 1 or parallel.data_parallel_size != 1:
            raise ValueError("CascadeKV supports one tensor-parallel group")
        if kv_cache_config is None or len(kv_cache_config.kv_cache_groups) != 1:
            raise ValueError("CascadeKV requires a single uniform KVCache group")
        self._page = kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size
        self._ranks = parallel.tensor_parallel_size
        self._mla = vllm_config.model_config.use_mla
        options = self._kv_transfer_config.kv_connector_extra_config
        required = ("io_config", "metadata_socket", "cache_namespace")
        unknown = options.keys() - {*required, "async_restore", "save_decode"}
        if unknown:
            raise ValueError(
                "Unknown CascadeKV kv_connector_extra_config keys: "
                + ", ".join(sorted(unknown))
            )
        for key in required:
            if not isinstance(options.get(key), str) or not options[key].strip():
                raise ValueError(f"CascadeKV requires a nonempty string for {key}")
        self._profile = options["io_config"]
        self._socket = options["metadata_socket"]
        namespace = options["cache_namespace"]
        seed = getenv("PYTHONHASHSEED")
        if seed is None or not seed.isdecimal() or int(seed) > 4294967295:
            raise ValueError("CascadeKV requires a fixed numeric PYTHONHASHSEED")
        model = vllm_config.model_config
        layout_kind, self._capacity = native.profile_info(self._profile)
        if (
            str(model.dtype) != "torch.bfloat16"
            or vllm_config.cache_config.cache_dtype not in ("auto", "bfloat16")
        ):
            raise ValueError("CascadeKV requires BF16 KVCache")
        layout = (
            namespace,
            seed,
            model.model,
            model.revision,
            str(model.dtype),
            vllm_config.cache_config.cache_dtype,
            layout_kind,
            self._mla,
            self._page,
            vllm_config.cache_config.prefix_caching_hash_algo,
        )
        # Different prefill splits can change BF16 MLA values for the same prefix.
        if self._mla:
            layout += (vllm_config.scheduler_config.max_num_batched_tokens,)
        layout += self.layout_tag
        self._fingerprint = sha256(repr(layout).encode()).hexdigest()
        save_decode = options.get("save_decode", False)
        if not isinstance(save_decode, bool):
            raise ValueError("save_decode must be a boolean")
        self._hashes = {} if save_decode else None
        self._async = options.get("async_restore", True)
        if not isinstance(self._async, bool):
            raise ValueError("async_restore must be a boolean")
        # A synchronous plan pins slots only for its scheduling step. Async
        # receives hold references until vLLM reports completion on every rank.
        if vllm_config.scheduler_config.async_scheduling and not self._async:
            raise ValueError("synchronous restore requires --no-async-scheduling")
        engine = sha256(self._kv_transfer_config.engine_id.encode()).hexdigest()
        self._path = f"/dev/shm/cascadekv-{getuid()}-{engine}"
        self._worker = self._index = None
        if self.early_export:
            self._init_export(
                role == KVConnectorRole.WORKER,
                model,
                kv_cache_config.kv_cache_groups[0].layer_names,
            )
        if role == KVConnectorRole.SCHEDULER:
            self._index = native.Index(
                self._path,
                self._capacity,
                self._ranks,
                self._page,
                self._async,
                self._profile,
                self._socket,
                self._fingerprint,
            )

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        stride = native.BLOCK_TOKENS // self._page
        # Each selected page hash already includes every preceding vLLM page.
        keys = request.block_hashes[stride - 1 :: stride]
        hits = self._index.lookup(
            request.request_id, keys, request.num_tokens, num_computed_tokens
        )
        if self._hashes is not None:
            # vLLM extends this list in-place as output tokens are accepted.
            self._hashes[request.request_id] = request.block_hashes
        return hits, self._async and hits > 0

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self._index.allocate(
            request.request_id, blocks.get_block_ids()[0], num_external_tokens
        )

    def build_connector_meta(self, scheduler_output):
        scheduled = scheduler_output.num_scheduled_tokens
        for req in scheduler_output.scheduled_new_reqs:
            self._index.advance(
                req.req_id, [], req.num_computed_tokens, scheduled[req.req_id]
            )
        cached = scheduler_output.scheduled_cached_reqs
        block = native.BLOCK_TOKENS
        for i, rid in enumerate(cached.req_ids):
            pages = cached.new_block_ids[i]
            # Resumed requests received a complete new block table at allocation.
            extra = pages[0] if pages and rid not in cached.resumed_req_ids else []
            computed = cached.num_computed_tokens[i]
            count = scheduled[rid]
            # Decode steps without new pages or a full prefix need no index work.
            start, end = computed // block, (computed + count) // block
            if self._hashes is not None and end > start:
                stride = block // self._page
                keys = self._hashes[rid][
                    (start + 1) * stride - 1 : end * stride : stride
                ]
                if keys:
                    self._index.extend(rid, start, keys)
            if extra or start != end:
                self._index.advance(rid, extra, computed, count)
        return TransferPlan(*self._index.plan())

    def request_finished(self, request, block_ids):
        if self._hashes is not None:
            self._hashes.pop(request.request_id, None)
        self._index.drop(request.request_id)
        return False, None

    def _register(
        self, pools, layers, blocks, page, width, value_width=0, heads=0,
        *, layout=native.DeviceLayout.PACKED,
    ):
        if page != self._page or not all(
            t.device.type == native.DEVICE
            and t.device == pools[0].device
            and t.is_contiguous()
            and str(t.dtype) == "torch.bfloat16"
            for t in pools
        ):
            raise ValueError("Unsupported KVCache geometry, dtype or device layout")
        if self.early_export:
            self._open_export(pools[0].device, layers)
        self._worker = native.Worker(
            self._path,
            self._profile,
            get_tensor_model_parallel_rank(),
            self._ranks,
            pools[0].device.index,
            page,
            layers,
            width,
            blocks,
            self._capacity,
            [t.data_ptr() for t in pools],
            self._async,
            self._socket,
            self._fingerprint,
            value_width,
            self._mla,
            heads,
            layout,
        )

        self._needs_device_fence = self._worker.needs_device_fence

    def start_load_kv(self, forward_context, **kwargs):
        plan = self._get_connector_metadata()
        if self.early_export:
            self._prepare_save(plan.writes)
        if not plan.reads:
            return
        stream = self._restore_stream() if self._needs_device_fence else None
        if plan.groups:
            self._worker.submit(plan.reads, plan.groups, stream)
        else:
            self._worker.restore(plan.reads, stream)

    def get_finished(self, finished_req_ids):
        if self._async:
            ids = self._worker.finished()
            if ids:
                return None, set(ids)
        return None, None

    def wait_for_layer_load(self, layer_name):
        pass  # All layers are ready before forward.

    def shutdown(self):
        try:
            if self._worker is not None:
                self._worker.flush()
        finally:
            self._worker = self._index = None
