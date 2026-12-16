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


@dataclass
class TransferPlan(KVConnectorMetadata):
    reads: bytes
    writes: bytes
    groups: list[tuple[str, int]]


class CascadeKVConnector(KVConnectorBase_V1):
    """Single-node tensor-parallel connector. The engine owns the GPU pages."""

    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config, role, kv_cache_config)
        parallel = vllm_config.parallel_config
        if parallel.pipeline_parallel_size != 1 or parallel.data_parallel_size != 1:
            raise ValueError("CascadeKV supports one tensor-parallel group")
        if kv_cache_config is None or len(kv_cache_config.kv_cache_groups) != 1:
            raise ValueError("CascadeKV requires a single uniform KVCache group")
        self._page = kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size
        self._ranks = parallel.tensor_parallel_size
        self._mla = vllm_config.model_config.use_mla
        self._options = self._kv_transfer_config.kv_connector_extra_config
        self._profile = self._options.get("io_config", "")
        self._socket = self._options.get("metadata_socket", "")
        namespace = self._options.get("cache_namespace")
        if not namespace or not self._profile or not self._socket:
            raise ValueError(
                "CascadeKV requires io_config, metadata_socket and cache_namespace"
            )
        seed = getenv("PYTHONHASHSEED")
        if seed is None or not seed.isdecimal() or int(seed) > 4294967295:
            raise ValueError("CascadeKV requires a fixed numeric PYTHONHASHSEED")
        model = vllm_config.model_config
        layout = (
            namespace,
            seed,
            model.model,
            model.revision,
            str(model.dtype),
            vllm_config.cache_config.cache_dtype,
            self._ranks,
            self._mla,
            self._page,
            vllm_config.cache_config.prefix_caching_hash_algo,
        )
        # Different prefill splits can change BF16 MLA values for the same prefix.
        if self._mla:
            layout += (vllm_config.scheduler_config.max_num_batched_tokens,)
        self._fingerprint = sha256(repr(layout).encode()).hexdigest()
        save_decode = self._options.get("save_decode", False)
        if not isinstance(save_decode, bool):
            raise ValueError("save_decode must be a boolean")
        self._hashes = {} if save_decode else None
        self._async = self._options.get("async_restore", True)
        if not isinstance(self._async, bool):
            raise ValueError("async_restore must be a boolean")
        # A synchronous plan pins slots only for its scheduling step. Async
        # receives hold references until vLLM reports completion on every rank.
        if vllm_config.scheduler_config.async_scheduling and not self._async:
            raise ValueError("synchronous restore requires --no-async-scheduling")
        stage = self._options.get("stage", "full")
        if stage not in native.Stage.__members__:
            raise ValueError("stage must be base, cc, cc_scheduler or full")
        self._stage = native.Stage.__members__[stage]
        self._capacity = int(self._options.get("capacity", 16384))
        engine = sha256(self._kv_transfer_config.engine_id.encode()).hexdigest()
        self._path = f"/dev/shm/cascadekv-{getuid()}-{engine}"
        self._worker = self._index = None
        self._export = None
        self._remaining = None
        self._early = False
        self._layers = ()
        if (
            role == KVConnectorRole.WORKER
            and stage in ("cc_scheduler", "full")
            and vllm_config.model_config.enforce_eager
        ):
            self._layers = tuple(kv_cache_config.kv_cache_groups[0].layer_names)
        if role == KVConnectorRole.SCHEDULER:
            self._index = native.Index(
                self._path,
                self._capacity,
                self._ranks,
                self._page,
                self._async,
                stage != "full",
                self._profile,
                self._socket,
                self._fingerprint,
            )

    @property
    def prefer_cross_layer_blocks(self):
        return not self._mla

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config):
        return None if vllm_config.model_config.use_mla else "NHD"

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

    def _register(self, pools, layers, blocks, page, width):
        if page != self._page or not all(
            t.is_cuda and t.is_contiguous() for t in pools
        ):
            raise ValueError(
                "Unsupported GPU page geometry or non-contiguous KV layout"
            )
        if self._layers and len(self._layers) == layers:
            self._export = torch.cuda.Stream(device=pools[0].device)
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
            int(self._options.get("staging_gib", 50)),
            self._stage,
            [t.data_ptr() for t in pools],
            self._async,
            self._socket,
            self._fingerprint,
        )

    def register_cross_layers_kv_cache(self, kv_cache, attn_backend):
        order = attn_backend.get_kv_cache_stride_order(
            include_num_layers_dimension=True
        )
        if tuple(order) != (2, 0, 1, 3, 4, 5) or kv_cache.shape[2] != 2:
            raise ValueError("Expected a FlashAttention NHD cross-layer pool")
        blocks, layers, _, page, heads, dim = kv_cache.shape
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
        self._register(pools, len(pools), blocks, page, dim * pools[0].element_size())

    def start_load_kv(self, forward_context, **kwargs):
        plan = self._get_connector_metadata()
        self._remaining = set(self._layers) if plan.writes and self._export else None
        self._early = False
        if plan.groups:
            self._worker.submit(plan.reads, plan.groups)
        elif plan.reads:
            self._worker.restore(plan.reads)

    def get_finished(self, finished_req_ids):
        if self._async:
            ids = self._worker.finished()
            if ids:
                return None, set(ids)
        return None, None

    def wait_for_layer_load(self, layer_name):
        pass  # All layers are ready before forward.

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

    def shutdown(self):
        try:
            if self._worker is not None:
                self._worker.flush()
        finally:
            self._worker = self._index = None
