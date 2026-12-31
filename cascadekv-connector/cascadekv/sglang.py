# SPDX-License-Identifier: Apache-2.0
"""Direct integration with SGLang's UnifiedRadixCache external linker."""

from concurrent.futures import Future, ThreadPoolExecutor
from hashlib import sha256
from itertools import count
from uuid import uuid4

import torch
import torch.distributed as dist
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    UnifiedCacheLinker,
)

from . import _cascadekv as native


def _planes(pool):
    if hasattr(pool, "kv_buffer"):
        layout = native.DeviceLayout.PACKED
        tensors = list(pool.kv_buffer)
    else:
        layout = native.DeviceLayout.SEPARATE_KV
        tensors = [
            t for pair in zip(pool.k_buffer, pool.v_buffer, strict=True) for t in pair
        ]
    first = tensors[0]
    if (
        first.ndim != 3
        or first.device.type != "cuda"
        or any(
            t.shape != first.shape
            or t.dtype != torch.bfloat16
            or t.device != first.device
            or not t.is_contiguous()
            for t in tensors
        )
    ):
        raise ValueError(
            "expected uniform contiguous BF16 [slot, head, dim] KVCache planes"
        )
    return layout, tensors


def _pages(transfer):
    # The paged allocator returns a consecutive, aligned run per page.
    # Copy only the first slot of each page to the host.
    block = native.BLOCK_TOKENS
    slots = transfer.device_indices
    if slots.ndim != 1 or slots.numel() != len(transfer.keys) * block:
        raise ValueError("expected one complete page per storage key")
    starts = slots[::block].tolist()
    if any(s % block for s in starts):
        raise ValueError("unaligned KVCache page")
    return [s // block for s in starts]


class CascadeKVLinker(UnifiedCacheLinker):
    """Restore directly into SGLang's allocated slots before request admission."""

    load_mode = "prefetch"
    supported_load_modes = ("prefetch",)

    def __init__(
        self, server_args, params, *, components, extra_config, forward_stream=None
    ):
        if native.BACKEND != "cuda" or params.page_size != native.BLOCK_TOKENS:
            raise ValueError("CascadeKV SGLang requires CUDA and --page-size 256")
        if (
            components != {ComponentType.FULL}
            or params.pp_size != 1
            or params.attn_cp_size != 1
            or params.sidecar_draft_device_pools
            or params.mtp_draft_device_pools
        ):
            raise ValueError(
                "expected a single full-attention TP group without draft pools"
            )
        self.forward_stream = forward_stream
        self.group = params.attn_tp_cache_group or params.tp_cache_group
        self.rank, self.tp = 0, 1
        if dist.is_initialized():
            self.rank = dist.get_rank(self.group)
            self.tp = dist.get_world_size(self.group)
        profile = extra_config["io_config"]
        kind, capacity = native.profile_info(profile)
        pool = params.token_to_kv_pool_allocator.get_kvcache()
        self.pools = {PoolName.KV: pool}
        layout, planes = _planes(pool)
        mla = kind == "mla"
        rows, heads, dim = planes[0].shape
        layers = len(planes) // (2 if layout == native.DeviceLayout.SEPARATE_KV else 1)
        self.layer_done_counter = LayerWiseLoadCounter(layers)
        self._export = torch.cuda.Stream(device=planes[0].device)
        identity = (
            "sglang",
            extra_config["cache_namespace"],
            server_args.model_path,
            server_args.revision,
            kind,
            params.page_size,
            "bfloat16",
        )
        fingerprint = sha256(repr(identity).encode()).hexdigest()
        engine = bytearray(16) if self.rank else bytearray(uuid4().bytes)
        self._broadcast(engine)
        self._session = native.PageSession(
            engine.hex(),
            profile,
            self.rank,
            self.tp,
            planes[0].device.index,
            layers,
            heads * dim * planes[0].element_size(),
            rows // params.page_size,
            capacity,
            [t.data_ptr() for t in planes],
            extra_config["metadata_socket"],
            fingerprint,
            mla,
            0 if mla else heads,
            layout,
        )
        self._ids = count()
        self._loads = {}
        self._completions = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ckv-done"
        )

    def _broadcast(self, buf):
        if self.tp > 1:
            dist.broadcast(
                torch.frombuffer(buf, dtype=torch.uint8), group=self.group, group_src=0
            )

    def _reserve(self, keys):
        if self.tp == 1:
            return self._session.reserve(keys)
        # All ranks enter the same collective even if the coordinator fails.
        packet = bytearray(1 + len(keys) * native.TICKET_BYTES)
        try:
            if not self.rank:
                packet[1:] = self._session.reserve(keys)
                packet[0] = 1
        finally:
            self._broadcast(packet)
        if not packet[0]:
            raise RuntimeError("rank 0 failed to reserve KVCache pages")
        return bytes(memoryview(packet)[1:])

    def lookup(self, rid, transfers):
        (kv,) = transfers
        return list(range(1, self._session.probe(kv.keys) + 1))

    def prefetch(self, transfers):
        (kv,) = transfers
        pages = _pages(kv)
        # _pages waits for the indices. The worker fences the previous forward
        # on its producer stream before reusing the destination pages.
        producer = (
            self.forward_stream.cuda_stream if self.forward_stream is not None else None
        )
        key = str(next(self._ids))
        # An existing waiter can receive this ID while submit releases the GIL.
        # A cancelled request still owns its pages until the last H2D fence.
        future = Future()
        future.set_running_or_notify_cancel()
        self._loads[key] = future
        accepted = False
        try:
            accepted = self._session.prefetch(key, kv.keys, pages, producer)
        finally:
            if not accepted:
                self._loads.pop(key, None)
        if not accepted:
            return None
        self._completions.submit(self._complete_one)
        return future

    def _complete_one(self):
        # Wait in native code without the GIL. Resolve whichever request
        # actually finished, even when a later staging hit beats an SSD read.
        try:
            key = self._session.wait_finished()
        except Exception as exc:
            while self._loads:
                self._loads.popitem()[1].set_exception(exc)
        else:
            self._loads.pop(key).set_result(True)

    def offload(self, transfers, session_id=None):
        (kv,) = transfers
        ready = self.record_transfer_ready()
        pages = _pages(kv)
        # Each rank owns its device addresses. Only the storage slots and
        # generations are common to the whole TP group.
        plan = self._reserve(kv.keys)
        ready.wait(self._export)
        self._session.offload(plan, pages, self._export.cuda_stream)
        return True

    def num_completed_offloads(self):
        return self._session.num_completed_offloads()

    def pop_completed_offload(self):
        return self._session.pop_completed_offload()

    def reset(self):
        self._session.reset()
        self._completions.submit(lambda: None).result()

    def close(self):
        if self._session is not None:
            try:
                self._session.reset()
            finally:
                self._completions.shutdown()
                self._session = None

    # Required by UnifiedCacheLinker. Prefetch resolves the entire page before
    # admission and never queues layer-wise transfers.
    def load(self, rid, transfers):
        return False

    def start_layer_wise_loading(self):
        return -1

    def finish_layer_wise_loading(self, counter_index):
        return True

    def cancel_queued_load(self, rid):
        return False
