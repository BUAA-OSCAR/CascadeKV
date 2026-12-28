# SPDX-License-Identifier: Apache-2.0
"""Translate vLLM V1 scheduler and worker calls into native operations."""

from dataclasses import dataclass
from hashlib import sha256
import json
from os import getenv, getuid

from vllm.distributed import get_tensor_model_parallel_rank
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)

from . import _cascadekv as native

if native.DEVICE == "npu":
    from .ascend import DeviceAdapter
else:
    from .cuda import DeviceAdapter


@dataclass
class TransferPlan(KVConnectorMetadata):
    reads: bytes
    writes: bytes
    groups: list[tuple[str, int]]


class CascadeKVConnector(DeviceAdapter, KVConnectorBase_V1):
    """Single-node tensor-parallel connector. The engine owns the device pages."""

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
        # Only verified, canonical file formats can share a prefix across TP.
        # The metadata join still checks the live rank count and chunk size.
        self._portable, self._capacity = native.profile_info(self._profile)
        if "capacity_gib" in self._options:
            raise ValueError("Set capacity_gib only in the I/O profile")
        if "capacity" in self._options and int(self._options["capacity"]) != self._capacity:
            raise ValueError(
                "Connector capacity differs from the I/O profile. "
                "Remove capacity from kv_connector_extra_config."
            )
        if "staging_gib" in self._options:
            with open(self._profile, encoding="utf-8") as profile:
                if "staging_gib" in json.load(profile):
                    raise ValueError(
                        "Set staging_gib only in io.json for an instance budget. "
                        "Remove the per-rank staging_gib from kv_connector_extra_config."
                    )
        if self._portable:
            config = model.hf_text_config
            pages = self._portable == "page"
            allowed_tp = (1, 2, 4, 8) if pages else (1, 2)
            if (native.DEVICE != "cuda" or self._ranks not in allowed_tp
                    or self._options.get("stage", "full") != "full"
                    or str(model.dtype) != "torch.bfloat16"
                    or vllm_config.cache_config.cache_dtype not in ("auto", "bfloat16")):
                raise ValueError(f"Portable KV requires CUDA, full, BF16 and TP in {allowed_tp}")
            # Use the live attention structure, independent of model naming.
            if pages:
                heads = config.num_attention_heads
                dim = getattr(config, "head_dim", None)
                valid = (not self._mla and config.num_hidden_layers == 48
                         and config.num_key_value_heads == 8 and heads > 0
                         and heads % self._ranks == 0
                         and (dim == 128 if dim is not None
                              else config.hidden_size == heads * 128))
            else:
                valid = (self._portable == "mla" and self._mla
                         and config.num_hidden_layers == 27
                         and config.kv_lora_rank == 512
                         and config.qk_rope_head_dim == 64)
            if not valid:
                raise ValueError("Model KV structure does not match the CascadeKV profile")
        layout = (
            namespace,
            seed,
            model.model,
            model.revision,
            str(model.dtype),
            vllm_config.cache_config.cache_dtype,
            self._portable or self._ranks,
            self._mla,
            self._page,
            vllm_config.cache_config.prefix_caching_hash_algo,
        )
        # Different prefill splits can change BF16 MLA values for the same prefix.
        if self._mla:
            layout += (vllm_config.scheduler_config.max_num_batched_tokens,)
        layout += self.layout_tag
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
        engine = sha256(self._kv_transfer_config.engine_id.encode()).hexdigest()
        self._path = f"/dev/shm/cascadekv-{getuid()}-{engine}"
        self._worker = self._index = None
        if self.early_export:
            self._init_export(
                role == KVConnectorRole.WORKER,
                stage,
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
                stage != "full",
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

    def _register(self, pools, layers, blocks, page, width, value_width=0):
        if page != self._page or not all(
            t.device.type == native.DEVICE
            and t.device == pools[0].device
            and t.is_contiguous()
            for t in pools
        ):
            raise ValueError(
                "Unsupported device page geometry or non-contiguous KV layout"
            )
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
            int(self._options.get("staging_gib", 50)),
            self._stage,
            [t.data_ptr() for t in pools],
            self._async,
            self._socket,
            self._fingerprint,
            value_width,
            self._mla,
        )

    def start_load_kv(self, forward_context, **kwargs):
        plan = self._get_connector_metadata()
        if self.early_export:
            self._prepare_save(plan.writes)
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

    def shutdown(self):
        try:
            if self._worker is not None:
                self._worker.flush()
        finally:
            self._worker = self._index = None
