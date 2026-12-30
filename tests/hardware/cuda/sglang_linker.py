# SPDX-License-Identifier: Apache-2.0
"""Exercise the released SGLang factory and real CUDA/uring copies with synthetic KV."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch
import torch.distributed as dist
from torch.multiprocessing import spawn


def exercise(rank, tp, root, mla, restart):
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, MLATokenToKVPool
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.mem_cache.unified_cache.linker_factory import (
        create_unified_cache_linker,
    )

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=(root / f"group-{restart}").as_uri(),
        rank=rank,
        world_size=tp,
    )
    options = dict(size=768, page_size=256, dtype=torch.bfloat16, device="cuda")
    if mla:
        pool = MLATokenToKVPool(
            **options,
            layer_num=9,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            enable_memory_saver=False,
        )
        planes = pool.kv_buffer
    else:
        pool = MHATokenToKVPool(
            **options,
            layer_num=8,
            head_num=4 // tp,
            head_dim=128,
            enable_memory_saver=False,
        )
        planes = [*pool.k_buffer, *pool.v_buffer]
    allocator = PagedTokenToKVPoolAllocator(**options, kvcache=pool, need_sort=False)
    params = CacheInitParams(
        False, None, allocator, 256, tp_cache_group=dist.group.WORLD
    )
    linker = create_unified_cache_linker(
        ServerArgs(model_path="test-model", device="cuda"),
        params,
        backend="dynamic",
        components={ComponentType.FULL},
        forward_stream=torch.cuda.Stream(),
        config=dict(
            linker="CascadeKVLinker",
            linker_module_path="cascadekv.sglang",
            load_mode="prefetch",
            prefetch_policy="wait_complete",
            linker_extra_config=dict(
                io_config=str(root / "io.json"),
                metadata_socket=str(root / "meta.sock"),
                cache_namespace="test",
            ),
        ),
    )
    keys = ["prefix-a", "prefix-b"]
    slots = allocator.alloc(768)
    src = slots[:512]
    dst = torch.cat((slots[512:], slots[:256]))
    lookup = [PoolTransfer(PoolName.KV, keys=keys)]
    torch.manual_seed(7 if mla else 7 + rank)
    values = [
        torch.randn((512, *t.shape[1:]), dtype=t.dtype, device=t.device) for t in planes
    ]
    try:
        if not restart:
            assert not linker.lookup("cold", lookup)
            # A failed reservation must not strand peers in the broadcast.
            expected_error = RuntimeError if rank else ValueError
            try:
                linker._reserve([""])
            except expected_error as exc:
                assert ("rank 0" if rank else "invalid key") in str(exc)
            else:
                raise AssertionError("invalid key was accepted")
            for t, v in zip(planes, values):
                t[src] = v
            store = [PoolTransfer(PoolName.KV, device_indices=src, keys=keys)]
            assert linker.offload(store)
            # The duplicate is skipped immediately but cannot pass the first write.
            assert linker.offload(store)
            deadline = time.monotonic() + 10
            while linker.num_completed_offloads() < 2:
                assert time.monotonic() < deadline
                time.sleep(0.001)
            assert linker.pop_completed_offload()
            assert not linker.pop_completed_offload()
            assert linker.num_completed_offloads() == 0
            dist.barrier()
        assert linker.lookup("hit", lookup) == [1, 2]
        # A shorter hit after probing must release the partial lease.
        stale = PoolTransfer(PoolName.KV, device_indices=dst, keys=[keys[0], "gone"])
        assert linker.prefetch([stale]) is None
        assert not linker._loads
        # Poison every row and verify non-adjacent destination pages bit for bit.
        for t in planes:
            t.zero_()
        # SGLang resolves the common prefix across TP ranks before submission.
        torch.cuda.synchronize()
        dist.barrier()
        future = linker.prefetch(
            [PoolTransfer(PoolName.KV, device_indices=dst, keys=keys)]
        )
        assert future is not None and not future.cancel() and future.result(timeout=15)
        for t, v in zip(planes, values):
            assert torch.equal(t[dst], v)
            assert not torch.count_nonzero(t[512:768])
        total = torch.tensor(linker._session.read_bytes)
        dist.all_reduce(total)
        payload = sum(t.numel() * t.element_size() for t in values)
        expected = payload * (1 if mla else tp) if restart else 0
        assert total.item() == expected, (total.item(), expected)
        if rank == 0:
            print(f"PASS tp={tp} mla={mla} restart={restart} read_bytes={total.item()}")
    finally:
        linker.close()
        dist.destroy_process_group()


def run(meta, tp, mla):
    with tempfile.TemporaryDirectory(prefix="ckv-link-") as tmp:
        root = Path(tmp)
        cores = sorted(os.sched_getaffinity(0))
        model = (
            dict(num_hidden_layers=9, kv_lora_rank=512, qk_rope_head_dim=64)
            if mla
            else dict(
                num_hidden_layers=8,
                num_attention_heads=8,
                num_key_value_heads=4,
                head_dim=128,
            )
        )
        (root / "config.json").write_text(json.dumps(model))
        config = root / "io.json"
        config.write_text(
            json.dumps(
                dict(
                    backend="io_uring",
                    storage_path=str(root / "pool"),
                    capacity=4,
                    model_config=str(root / "config.json"),
                    ranks=tp,
                    cores=cores[:tp],
                    snapshot_core=cores[tp],
                    staging_gib=1,
                    read_priority=True,
                    snapshot_interval_ms=5000,
                )
            )
        )
        sock = root / "meta.sock"
        for restart in (False, True):
            proc = subprocess.Popen(
                [meta, config, sock], env=dict(os.environ, CUDA_VISIBLE_DEVICES="")
            )
            try:
                deadline = time.monotonic() + 10
                while not sock.exists():
                    assert proc.poll() is None and time.monotonic() < deadline
                    time.sleep(0.01)
                spawn(exercise, args=(tp, root, mla, restart), nprocs=tp)
            finally:
                proc.terminate()
                assert proc.wait(timeout=10) == 0


if __name__ == "__main__":
    for mla in (False, True):
        run(sys.argv[1], int(sys.argv[2]), mla)
