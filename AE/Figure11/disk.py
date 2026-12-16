# SPDX-License-Identifier: Apache-2.0
"""LMCache v0.4.3 LocalDisk O_DIRECT with counted, paced writes."""

# Standard
import asyncio
import random
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence

# Third Party
import torch

# First Party
from lmcache.utils import CacheEngineKey
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObjMetadata,
    TensorMemoryObj,
)
from lmcache.v1.metadata import LMCacheMetadata
from lmcache.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.v1.storage_backend.local_disk_backend import LocalDiskBackend

GIB = 1024**3
MIB = 1024**2
DTYPE = torch.bfloat16
FORMAT = MemoryFormat.KV_2LTD


def start_loop() -> tuple[asyncio.AbstractEventLoop, threading.Thread]:
    """Start the event loop required by LocalDiskBackend."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    return loop, thread


def make_shape(chunk_bytes: int) -> torch.Size:
    """Build a valid KV_2LTD shape with exactly ``chunk_bytes`` bytes."""
    bytes_per_token = 2 * DTYPE.itemsize
    if chunk_bytes % bytes_per_token:
        raise ValueError("chunk size must be divisible by four bytes")
    return torch.Size([2, 1, chunk_bytes // bytes_per_token, 1])


def make_metadata(shape: torch.Size) -> LMCacheMetadata:
    """Build model metadata consistent with the benchmark chunk shape."""
    return LMCacheMetadata(
        model_name="local_disk_cpu_pressure",
        world_size=1,
        local_world_size=1,
        worker_id=0,
        local_worker_id=0,
        kv_dtype=DTYPE,
        kv_shape=(1, 2, shape[2], 1, 1),
        chunk_size=shape[2],
    )


def make_aligned_source(
    shape: torch.Size,
    alignment: int,
) -> tuple[TensorMemoryObj, torch.Tensor]:
    """Create one page-aligned source object used to prepare disk files."""
    num_bytes = shape.numel() * DTYPE.itemsize
    base = torch.empty(num_bytes + alignment, dtype=torch.uint8)
    offset = (-base.data_ptr()) % alignment
    raw_data = base[offset : offset + num_bytes]
    memory_obj = TensorMemoryObj(
        raw_data=raw_data,
        metadata=MemoryObjMetadata(
            shape=shape,
            dtype=DTYPE,
            address=0,
            phy_size=num_bytes,
            ref_count=1,
            pin_count=0,
            fmt=FORMAT,
            shapes=[shape],
            dtypes=[DTYPE],
        ),
        parent_allocator=None,
    )
    assert memory_obj.tensor is not None
    memory_obj.tensor.fill_(7)
    return memory_obj, base


def make_key(index: int) -> CacheEngineKey:
    """Create a deterministic benchmark cache key."""
    return CacheEngineKey("local_disk_cpu_pressure", 1, 0, index, DTYPE)


class CountingLocalDiskBackend(LocalDiskBackend):
    """LocalDiskBackend that records eviction count and deletion time."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.eviction_count = 0
        self.eviction_ns = 0
        self.eviction_stats_lock = threading.Lock()

    def batched_remove(
        self,
        keys: list[CacheEngineKey],
        force: bool = True,
    ) -> int:
        """Remove disk objects and account for time in the removal path."""
        start_ns = time.monotonic_ns()
        removed = super().batched_remove(keys, force=force)
        elapsed_ns = time.monotonic_ns() - start_ns
        with self.eviction_stats_lock:
            self.eviction_count += removed
            self.eviction_ns += elapsed_ns
        return removed

    def reset_eviction_stats(self) -> None:
        """Reset eviction counters before a measured case."""
        with self.eviction_stats_lock:
            self.eviction_count = 0
            self.eviction_ns = 0

    def get_eviction_stats(self) -> tuple[int, int]:
        """Return eviction count and cumulative removal time."""
        with self.eviction_stats_lock:
            return self.eviction_count, self.eviction_ns


class CompletionTracker:
    """Track completion callbacks from LocalDiskBackend's write workers."""

    def __init__(self, expected: int) -> None:
        self.expected = expected
        self.completed = 0
        self.lock = threading.Lock()
        self.done = threading.Event()

    def callback(self, _key: CacheEngineKey) -> None:
        """Record one completed disk write."""
        with self.lock:
            self.completed += 1
            if self.completed == self.expected:
                self.done.set()

    def wait(self, timeout: float) -> None:
        """Wait for all writes or raise a timeout with the observed count."""
        if not self.done.wait(timeout):
            raise TimeoutError(
                f"disk writes timed out: completed={self.completed}, expected={self.expected}"
            )


def submit_and_wait(
    backend: LocalDiskBackend,
    keys: Sequence[CacheEngineKey],
    source: Any,
    timeout: float = 300,
) -> None:
    """Submit a set of writes and wait until their metadata is published."""
    tracker = CompletionTracker(len(keys))
    backend.batched_submit_put_task(
        keys,
        [source] * len(keys),
        on_complete_callback=tracker.callback,
    )
    tracker.wait(timeout)


def fill(ctx, mib, seed):
    backend, key, store, _, _ = ctx
    total = 2048 // mib
    keys = [key(i) for i in range(total)]
    for i in range(0, total, 64):
        store(keys[i : i + 64])
    readers = keys[: 1024 // mib]
    if not all(backend.pin(k) for k in readers):
        raise RuntimeError("failed to pin the 1 GiB read set")
    store([key(i) for i in range(total, 2304 // mib)])
    random.Random(seed).shuffle(readers)
    obj = backend.get_blocking(readers[0])
    if obj is None:
        raise ValueError("missing validation block")
    try:
        if obj.get_size() != mib * MIB or not (obj.tensor == 7).all().item():
            raise ValueError("incorrect data or logical block size")
    finally:
        obj.ref_count_down()
    return readers


def until(deadline):
    time.sleep(max(0, deadline - time.monotonic()))


def measure(
    ctx,
    keys,
    mib,
    pressure,
    *,
    readers,
    rate,
    seconds,
    warmup,
    device_stat=None,
    stride=None,
):
    """Pressure selects expected victims. Rate independently selects offered writes."""
    if stride is None:
        stride = readers

    def sectors():
        return int(device_stat.read_text().split()[2]) if device_stat else 0

    first_sector = sectors()
    backend, key, _, victims, submit = ctx
    start = time.monotonic() + 0.2
    begin = start + warmup
    end = begin + seconds
    callbacks = []
    drained = threading.Event()
    writes = (warmup + seconds) * rate // mib

    def completed(_):
        callbacks.append(time.monotonic())
        if len(callbacks) == writes:
            drained.set()

    def writer():
        for i in range(writes):
            until(start + (i + 0.5) * mib / rate)
            submit([key(2304 // mib + i)], completed)
        if not drained.wait(60):
            raise TimeoutError("background writes did not drain")

    def reader(rank):
        count = 0
        all_reads = 0
        latency = 0.0
        i = rank
        until(start)
        while time.monotonic() < end:
            t0 = time.monotonic()
            obj = backend.get_blocking(keys[i % len(keys)])
            if obj is None:
                raise ValueError("missing foreground read")
            try:
                if obj.get_size() != mib * MIB:
                    raise ValueError("short foreground read")
            finally:
                obj.ref_count_down()
            t1 = time.monotonic()
            all_reads += 1
            if t0 >= begin and t1 <= end:
                count += 1
                latency += t1 - t0
            i += stride
        return count, latency, all_reads

    with ThreadPoolExecutor(readers + 1) as pool:
        jobs = [pool.submit(reader, r) for r in range(readers)]
        bg = pool.submit(writer) if rate else None
        samples = []
        for second in range(seconds + 1):
            until(begin + second)
            samples.append((time.monotonic(), victims(), sectors()))
        counts = [j.result() for j in jobs]
        if bg:
            bg.result()
    bins = [
        dict(
            start_s=t0 - begin,
            end_s=t1 - begin,
            victims=v1 - v0,
            device_read_bytes=(s1 - s0) * 512 if device_stat else None,
            write_mib=sum(t0 <= t < t1 for t in callbacks) * mib,
        )
        for (t0, v0, s0), (t1, v1, s1) in zip(samples, samples[1:])
    ]
    count = sum(n for n, _, _ in counts)
    all_bytes = sum(n for _, _, n in counts) * mib * MIB
    device_ratio = (
        (sectors() - first_sector) * 512 / all_bytes
        if device_stat and all_bytes
        else None
    )
    write_rate = sum(b["write_mib"] for b in bins) / seconds
    valid = (
        all(n > 0 for n, _, _ in counts)
        and all(0.85 < b["end_s"] - b["start_s"] < 1.15 for b in bins)
        and all(
            (b["write_mib"] > 0 if rate else b["write_mib"] == 0)
            and (b["victims"] > 0 if pressure else b["victims"] == 0)
            and (not device_stat or b["device_read_bytes"] > 0)
            for b in bins
        )
        and abs(write_rate - rate) <= 0.05 * rate
        and (
            not device_stat
            or (device_ratio is not None and abs(device_ratio - 1) <= 0.05)
        )
    )
    return dict(
        valid=valid,
        bins=bins,
        device_to_application_read_ratio=device_ratio,
        all_phase_read_bytes=all_bytes,
        reads=count,
        read_gib_s=count * mib / (1024 * seconds),
        mean_read_ms=1000 * sum(t for _, t, _ in counts) / count if count else None,
        write_mib_s=write_rate,
        reader_counts=[n for n, _, _ in counts],
    )


def run(mount, device, qd, full, seed):
    with tempfile.TemporaryDirectory(dir=mount, prefix="fig11-") as directory:
        shape = make_shape(MIB)
        meta = make_metadata(shape)
        cfg = LMCacheEngineConfig.from_defaults(
            chunk_size=shape[2],
            local_cpu=True,
            max_local_cpu_size=0.25,
            local_disk=directory,
            max_local_disk_size=2 if full else 4,
            extra_config={"use_odirect": True, "local_cpu.pinned_align_bytes": 4096},
        )
        loop, thread = start_loop()
        cpu = LocalCPUBackend(cfg, meta, dst_device="cpu")
        disk = CountingLocalDiskBackend(cfg, loop, cpu, dst_device="cpu", metadata=meta)
        try:
            if not disk.use_odirect or MIB % disk.os_disk_bs:
                raise RuntimeError("O_DIRECT is required")
            obj, keepalive = make_aligned_source(shape, 4096)

            def submit(keys, callback):
                disk.batched_submit_put_task(
                    keys, [obj] * len(keys), on_complete_callback=callback
                )

            ctx = (
                disk,
                make_key,
                lambda ks: submit_and_wait(disk, ks, obj, 60),
                lambda: disk.get_eviction_stats()[0],
                submit,
            )
            keys = fill(ctx, 1, seed)
            return measure(
                ctx,
                keys,
                1,
                full,
                readers=qd,
                rate=16,
                seconds=4,
                warmup=1,
                device_stat=device,
                stride=1,
            )
        finally:
            disk.close()
            cpu.close()
            loop.call_soon_threadsafe(loop.stop)
            thread.join(10)
            loop.close()
