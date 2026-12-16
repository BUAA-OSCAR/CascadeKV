#!/usr/bin/env python3
"""Collect bandwidth numbers from the four Figure 1 runs."""

import argparse
import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace

GIB = 2**30


def load(file):
    return json.loads(file.read_text())


def marker_rows(path, name):
    tag = "[" + name + "]"
    decoder = json.JSONDecoder()
    with path.open(errors="replace") as f:
        for line in f:
            if tag in line:
                yield decoder.raw_decode(line.split(tag, 1)[1].lstrip())[0]


def one_prompt(args):
    values = {}
    details = {}
    paths = [args.buffered, args.direct, args.mooncake]
    fingerprints = set()
    for path, name in zip(paths, ["Buffered", "Direct", "Mooncake"]):
        d = load(path / "bandwidth-summary.json")
        requests = load(path / "request-results.json")
        if not d["valid"] or d["tp_size"] != 2 or requests["num_unique_prompts"] != 1:
            raise ValueError(f"unvalidated single-prompt run: {path}")
        # The two engine adapters can serialize trace metadata differently.
        trace = load(path / "prompt-trace.json")
        fingerprints.add(tuple(trace["prompts"][0]))
        values["SSD → CPU", name] = d["logical_ssd_read"]["gib_s"]
        values["SSD → GPU", name] = d["ssd_to_gpu_end_to_end"]["gib_s"]
        if name == "Mooncake":
            interval = d["logical_ssd_read"]
            reads = [
                r
                for r in marker_rows(path / "client.log", "MOONCAKE_URING_READ_METRICS")
                if interval["start_ns"]
                <= r["start_ns"]
                < r["end_ns"]
                <= interval["end_ns"]
                and r["bytes"] > 0
                and not r["buffer_allocation_included"]
            ]
            size = sum(r["bytes"] for r in reads)
            if not reads or size < 0.99 * interval["bytes"]:
                raise ValueError("incomplete native Mooncake read evidence")
            spans = sorted((r["start_ns"], r["end_ns"]) for r in reads)
            last = active = 0
            for start, end in spans:
                active += max(0, end - max(start, last))
                last = max(last, end)
            # Exclude inter-batch RPC gaps from the native io_uring stage.
            values["SSD → CPU", name] = size / GIB / (active / 1e9)
            details["SSD → CPU", name] = dict(
                native_bytes=size,
                native_records=len(reads),
                fixed_buffer_records=sum(r["fixed_buffer"] for r in reads),
                native_span_gib_s=size / GIB / ((last - spans[0][0]) / 1e9),
                storage_rpc_span_gib_s=interval["gib_s"],
                scope="union of submit-to-CQE intervals",
            )
            values["CPU → GPU", "SGLang"] = d["ssd_to_gpu_end_to_end"]["h2d_only"][
                "gib_s"
            ]
        if name == "Direct":
            rows = [
                r
                for r in marker_rows(
                    path / "server.log", "LMCACHE_RETRIEVE_FINE_PROFILE"
                )
                if r.get("bytes", 0) > 0 and "h2d_host_end_ns" in r
            ]
            if {int(r["worker_id"]) for r in rows} != {0, 1} or sum(
                r["bytes"] for r in rows
            ) != d["ssd_to_gpu_end_to_end"]["bytes"]:
                raise ValueError("missing rank H2D profiles")
            span = max(r["h2d_host_end_ns"] for r in rows) - min(
                r["h2d_host_start_ns"] for r in rows
            )
            values["CPU → GPU", "vLLM"] = (
                sum(r["bytes"] for r in rows) * 1e9 / span / GIB
            )
    if len(fingerprints) != 1:
        raise ValueError("target prompt tokens differ")
    log = (args.spdk / "bdevperf.log").read_text(errors="replace")
    result = re.search(r"Total\s*:\s*[\d.]+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", log)
    if (
        not result
        or float(result[2])
        or float(result[3])
        or "IO size: 50331648" not in log
    ):
        raise ValueError("missing successful SPDK 48 MiB read")
    values["SSD → CPU", "SPDK"] = float(result[1]) / 1024
    return [
        dict(
            stage=s,
            backend=b,
            gib_s=v,
            pct_of_paper_32=100 * v / 32,
            **details.get((s, b), {}),
        )
        for (s, b), v in values.items()
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    opt = parser.parse_args()
    data = one_prompt(
        SimpleNamespace(
            **{
                key: opt.root / key
                for key in ("direct", "buffered", "mooncake", "spdk")
            }
        )
    )
    out = opt.out or opt.root
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    )
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["stage", "backend", "gib_s", "pct_of_paper_32"],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(data)
