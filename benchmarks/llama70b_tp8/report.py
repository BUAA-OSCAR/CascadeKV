# SPDX-License-Identifier: Apache-2.0
"""Validate the workload and merge GPU and SSD intervals across all ranks."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from benchmarks.common import GIB, read
from benchmarks.common.bandwidth import duration, transfers
from benchmarks.common.metrics import token_hash
from benchmarks.llama70b_tp8.run import TP, prompts

LABELS = {
    "spdk": "CascadeKV SPDK",
    "io_uring": "CascadeKV io_uring",
    "lmcache": "LMCache Disk",
    "mooncake": "Mooncake SSD",
    "fastfile": "SGLang HiCache FastFile",
}
HEADER = """| System | SSD GiB/s | E2E GiB/s | Prefill ms | TPOT ms/token | TTFT s | Query s | SSD GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"""


def files(root, pattern):
    paths = list(root.glob(pattern))
    if len(paths) != TP:
        raise ValueError(f"Expected {TP} {pattern} traces in {root}, got {len(paths)}")
    return paths


def traces(system, root):
    if system == "fastfile":

        def load(pattern, width):
            return np.vstack(
                [
                    np.fromfile(p, dtype="<i8").reshape(-1, width)[:, :3]
                    for p in files(root, pattern)
                ]
            )

        return load("readv-*.bin", 3), load("h2d-*.bin", 5)
    case = system
    if system in ("spdk", "io_uring"):
        root = root / "query"
        case = "cascadekv"
    files(root, "rank-*.bin" if case == "cascadekv" else "worker-*.bin")
    streams = list(transfers(root, case, TP))
    return tuple(np.vstack(x) for x in zip(*streams))


def summarize(system, root, expected):
    q = root / "query"
    rows = read(q / "rows.json")
    for phase in (read(root / "fill/rows.json"), rows):
        if [x["sha256"] for x in phase] != expected or any(
            len(x["ids"]) != 16 or x.get("prompt", 32768) != 32768 for x in phase
        ):
            raise ValueError(
                f"Unexpected prompts, order or generation length in {root}"
            )
    if system == "fastfile":
        for row, raw in zip(rows, read(q / "raw.json"), strict=True):
            meta = raw["meta_info"]
            if (
                raw["output_ids"] != row["ids"]
                or meta["cached_tokens"] != row["cached"]
            ):
                raise ValueError("Mismatched FastFile outputs")
            row["prefill_ms"] = 1000 * meta["prefill_latency"]
    start, end = read(q / "timing.json")["all"]
    if end <= start:
        raise ValueError("Invalid Query time")
    reads, copies = traces(system, root)

    def select(x):
        z = x[(x[:, 1] >= start) & (x[:, 1] < end)]
        if not len(z) or (z[:, 0] <= 0).any() or (z[:, 2] <= z[:, 1]).any():
            raise ValueError(f"Missing or invalid Query trace in {root}")
        return z

    r, g = select(reads), select(copies)
    read_gib = int(r[:, 0].sum()) / GIB
    ssd = duration(r[:, 1:]) / 1e9
    either = duration(np.vstack((r[:, 1:], g[:, 1:]))) / 1e9
    result = {
        "system": LABELS[system],
        "requests": len(rows),
        "input_sha256": hashlib.sha256("".join(expected).encode()).hexdigest(),
        "read_gib": read_gib,
        "ssd_active_s": ssd,
        "either_active_s": either,
        "ssd_gib_s": read_gib / ssd,
        "e2e_gib_s": read_gib / either,
        "query_s": (end - start) / 1e9,
        "cached_tokens_per_request": sorted({x["cached"] for x in rows}),
    }
    for key in ("ttft_ms", "prefill_ms", "tpot_ms"):
        values = [x[key] for x in rows]
        if not np.all(np.isfinite(values)) or min(values) <= 0:
            raise ValueError(f"Invalid {key} in {root}")
        result[key] = mean(values)
    return result


def table(rows):
    print(HEADER)
    for r in rows:
        print(
            "| {system} | {ssd_gib_s:.2f} | {e2e_gib_s:.2f} | {prefill_ms:,.2f} | {tpot_ms:,.2f} | {ttft_s:.2f} | {query_s:.2f} | {read_gib:.2f} |".format(
                **r, ttft_s=r["ttft_ms"] / 1000
            )
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "out",
        type=Path,
        nargs="?",
        help="Results root. Omit to print the reference run.",
    )
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    if a.out is None:
        rows = read(Path(__file__).with_name("reference.json"))
    else:
        expected = [token_hash(x) for x in prompts()]
        rows = [
            summarize(k, a.out / k, expected) for k in LABELS if (a.out / k).is_dir()
        ]
        if not rows:
            p.error("No system results under the supplied directory")
    if a.json:
        print(json.dumps(rows, indent=2))
    else:
        table(rows)


if __name__ == "__main__":
    main()
