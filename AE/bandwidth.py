"""Figure 8. Merge physical reads and their GPU transfers on one host clock."""

import csv
import json
import re
import warnings
from pathlib import Path

from common import read, write

GIB = 1 << 30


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


def cpu_misses(root):
    """Missing transfer files are valid only for a verified all-miss run."""
    requests = root / "requests.json"
    log = root / ("server.log" if (root / "server.log").exists() else "engine.log")
    if not requests.exists() or not log.exists():
        return False
    ids = {row["request_id"] for row in read(requests)["rows"]}
    if log.name == "engine.log":
        # Offline output IDs include the prompt index after the request index.
        ids = {key.split("-", 1)[0] for key in ids}
    seen = set()
    backend = False
    with log.open(errors="replace") as stream:
        for line in stream:
            if "Created backend: LocalCPUBackend" in line:
                backend = True
            if "Retrieved " in line:
                return False
            if "LMCache hit tokens:" not in line:
                continue
            if not re.search(r"LMCache hit tokens: 0, need to load: 0\b", line):
                return False
            key = line.partition("Reqid: ")[2].split(",", 1)[0]
            seen.add(key.removeprefix("chatcmpl-").rsplit("-", 1)[0])
    return backend and bool(ids) and seen == ids


def transfers(root, case):
    """Yield reads and GPU batches as (bytes, start_ns, end_ns) arrays."""
    import numpy as np

    if case == "cascadekv":
        # Default to TP2 if the engine configuration omits the rank count.
        engine = root / "engine.json"
        ranks = read(engine).get("tensor_parallel_size", 2) if engine.exists() else 2
        if type(ranks) is not int or ranks < 1:
            raise ValueError("invalid tensor_parallel_size")
        for rank in range(ranks):
            # One row per SSD chunk, with its matching GPU batch.
            samples = load(root / f"rank-{rank}.bin")
            if np.any(samples[:, 0] <= 0) or np.any(samples[:, 2] > samples[:, 3]):
                raise ValueError("invalid native read")
            yield samples[:, :3], samples[:, [0, 3, 4]]
        return
    if case == "disk" and (root / "short-read").exists():
        raise ValueError(f"short disk read, invalid bandwidth measurement in {root}")
    paths = list(root.glob("worker-*.bin"))
    if not paths or (case == "cpu" and not any(p.stat().st_size for p in paths)):
        if case == "cpu" and cpu_misses(root):
            empty = np.empty((0, 3), dtype="<i8")
            yield empty, empty
            return
        raise ValueError("no LMCache trace, check the LMCache v0.4.3 patch")
    workers = [load(path) for path in paths]
    if case == "mooncake":
        # Storage service threads can serve either rank.
        physical = mooncake_reads(root)
        if not len(physical):
            warnings.warn("Mooncake instrumentation enabled but no SSD reads observed")
        workers = [np.vstack([*workers, physical])]
    for worker in workers:
        # Positive rows time the read primitive. Negative rows identify a
        # synchronous batched_to_gpu and the retrieve call that issued it.
        io = worker[worker[:, 0] > 0, :3]
        if case == "cpu":
            if len(io):
                raise ValueError("unexpected SSD read in CPU mode")
            # Zero-byte MLA broadcasts and receiver placement still take time.
            copies = worker
        else:
            copies = worker[worker[:, 0] < 0]
            # Ignore CPU-only hits. A mixed batch has a single GPU fence.
            starts = np.sort(io[:, 1])
            lo = starts.searchsorted(copies[:, 1])
            hi = starts.searchsorted(copies[:, 3])
            copies = copies[hi > lo]
        gpu = copies[:, [0, 3, 4]]
        gpu[:, 0] *= -1
        yield io, gpu


def measure(root, case, workload, *, tpot_ms=None, save=True):
    import numpy as np

    streams = list(transfers(root, case))
    reads = np.vstack([r for r, _ in streams])
    gpu = np.vstack([g for _, g in streams])
    if np.any(reads[:, 1] >= reads[:, 2]) or np.any(gpu[:, 1] >= gpu[:, 2]):
        raise ValueError("invalid bandwidth timestamps")
    if case != "cpu" and len(reads) and not len(gpu):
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
        e2e_bytes = int(g[:, 0].sum()) if case == "cpu" else size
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
    if save:
        write(root / "bandwidth.json", result)
    return result


def report(parent, cases, workload, *, recompute=None, output=None):
    # Figure 7 can report latency without Figure 8 bandwidth measurements.
    if recompute is None and not any(
        (parent / case / "bandwidth.json").exists() for case in cases
    ):
        return []
    rows = []
    for case in cases:
        root = parent / case
        if recompute is None:
            data = read(root / "bandwidth.json")
        else:
            data = measure(root, case, workload, tpot_ms=recompute[case], save=False)
        expected = ["all", "fill", "replay"] if workload == "sharegpt" else ["all"]
        if [(r["case"], r["phase"]) for r in data] != [(case, k) for k in expected]:
            raise ValueError(f"unexpected bandwidth rows for {case}")
        if any("e2e_bytes" not in row for row in data):
            raise ValueError(f"missing e2e_bytes in {case}/bandwidth.json")
        for row in data:
            row.setdefault("tpot_ms", None)  # Leave TPOT blank without decode timings.
            if case == "cpu" and not row["e2e_bytes"] and row["e2e_gib_s"] is None:
                row["e2e_gib_s"] = "N/A"
        rows.extend(data)
    with ((output or parent) / "bandwidth.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows
