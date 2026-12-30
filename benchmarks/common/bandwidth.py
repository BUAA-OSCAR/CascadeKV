"""Merge physical reads and their GPU transfers on one host clock."""

import json
import warnings
from pathlib import Path

from . import GIB, read


def duration(spans):
    """Length of the union in ns. Skip gaps even inside a restore."""
    import numpy as np

    if not len(spans):
        return 0
    pairs = spans[spans[:, 0].argsort()]
    start, end = pairs.T
    last = np.maximum.accumulate(end)
    return int((last - np.maximum(start, np.r_[0, last[:-1]])).sum())


def load(path):
    import numpy as np

    if path.stat().st_size % 40:
        raise ValueError(f"truncated I/O trace: {path}")
    return np.fromfile(path, dtype="<i8").reshape(-1, 5)


def mooncake_reads(root):
    """The Mooncake patch records completed io_uring batches, excluding RPC time."""
    import numpy as np

    rows = []
    enabled = False
    marker = "[MOONCAKE_URING_READ_METRICS] "
    for name in ("server.log", "engine.log"):
        path = root / name
        if not path.exists():
            continue
        with path.open(errors="replace") as stream:
            for line in stream:
                if not enabled and "[MOONCAKE_URING_METRICS_ENABLED]" in line:
                    enabled = True
                if marker in line:
                    event, _ = json.JSONDecoder().raw_decode(line.split(marker, 1)[1])
                    rows.append(
                        [event["bytes"], event["start_ns"], event["end_ns"], 0, 0]
                    )
    if not rows and not enabled:
        raise ValueError(
            "no Mooncake io_uring trace, check the uring_file.cpp patch, "
            "MOONCAKE_URING_READ_METRICS and the loaded Mooncake build"
        )
    return np.asarray(rows, dtype="<i8").reshape(-1, 5)


def check_mooncake(env):
    # The store registers its io_uring buffer during engine startup.
    if env.get("MOONCAKE_URING_READ_METRICS") == "1" and env.get("AE_BANDWIDTH_DIR"):
        mooncake_reads(Path(env["AE_BANDWIDTH_DIR"]))


def transfers(root, case, ranks):
    """Yield reads and GPU batches as (bytes, start_ns, end_ns) arrays."""
    import numpy as np

    if case == "cascadekv":
        for rank in range(ranks):
            # A shared-read follower has a GPU interval but no physical I/O.
            samples = load(root / f"rank-{rank}.bin")
            physical = samples[:, 0] > 0
            if np.any(samples[~physical, :3]) or np.any(samples[:, 2] > samples[:, 3]):
                raise ValueError("invalid native read")
            yield samples[physical, :3], samples[:, [0, 3, 4]]
        return
    if case == "lmcache" and (root / "short-read").exists():
        raise ValueError(f"short disk read, invalid bandwidth measurement in {root}")
    paths = list(root.glob("worker-*.bin"))
    if not paths:
        raise ValueError("no LMCache trace, check the LMCache v0.4.3 patch")
    workers = [load(path) for path in paths]
    if case == "mooncake":
        # Storage service threads can serve either rank.
        physical = mooncake_reads(root)
        if not len(physical):
            warnings.warn("Mooncake instrumentation enabled but no SSD reads observed")
        if any(np.any(w[:, 0] > 0) for w in workers):
            raise ValueError("unexpected local disk reads in Mooncake trace")
        workers = [np.vstack([*workers, physical])]
    for worker in workers:
        # Positive rows time the read primitive. Negative rows identify a
        # synchronous batched_to_gpu and the retrieve call that issued it.
        io = worker[worker[:, 0] > 0, :3]
        copies = worker[worker[:, 0] < 0]
        # Ignore CPU-only hits. A mixed batch has a single GPU fence.
        starts = np.sort(io[:, 1])
        lo = starts.searchsorted(copies[:, 1])
        hi = starts.searchsorted(copies[:, 3])
        copies = copies[hi > lo]
        gpu = copies[:, [0, 3, 4]]
        gpu[:, 0] *= -1
        yield io, gpu


def measure(root, case, workload, ranks, *, tpot_ms=None):
    import numpy as np

    streams = list(transfers(root, case, ranks))
    reads = np.vstack([r for r, _ in streams])
    gpu = np.vstack([g for _, g in streams])
    if np.any(reads[:, 1] >= reads[:, 2]) or np.any(gpu[:, 1] >= gpu[:, 2]):
        raise ValueError("invalid bandwidth timestamps")
    if case == "cascadekv" and len(gpu) and not len(reads):
        raise ValueError("shared GPU transfers without a physical read")
    if len(reads) and not len(gpu):
        raise ValueError("no GPU completion matched SSD reads")
    split = read(root / "replay_ns.json") if workload == "sharegpt" else None
    phases = [("all", 0, 2**63 - 1)]
    if split:
        phases += [("fill", 0, split), ("replay", split, 2**63 - 1)]
    result = []
    for phase, start, end in phases:
        r = reads[(reads[:, 1] >= start) & (reads[:, 1] < end)]
        g = gpu[(gpu[:, 1] >= start) & (gpu[:, 1] < end)]
        size = int(r[:, 0].sum())
        e2e_bytes = size
        ssd = duration(r[:, 1:])
        active = duration(np.vstack((r[:, 1:], g[:, 1:])))
        if size and not len(g):
            raise ValueError(f"missing GPU intervals in {phase}")
        result.append(
            dict(
                case=case,
                phase=phase,
                tpot_ms=tpot_ms[phase] if tpot_ms else None,
                reads=len(r),
                read_bytes=size,
                e2e_bytes=e2e_bytes,
                ssd_active_s=ssd / 1e9,
                gpu_active_s=duration(g[:, 1:]) / 1e9,
                either_active_s=active / 1e9,
                ssd_gib_s=size * 1e9 / (GIB * ssd) if size else None,
                e2e_gib_s=e2e_bytes * 1e9 / (GIB * active) if e2e_bytes else None,
            )
        )
    return result
