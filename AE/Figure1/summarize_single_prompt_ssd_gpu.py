#!/usr/bin/env python3
"""Summarize a one-replay SSD-to-GPU bandwidth microbenchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

GIB = 1024**3


def marker_records(path: Path, marker: str) -> list[dict[str, Any]]:
    """Return JSON objects following a structured log marker."""
    if not path.exists():
        return []
    prefix = f"[{marker}]"
    decoder = json.JSONDecoder()
    records: list[dict[str, Any]] = []
    for line in path.read_text(errors="replace").splitlines():
        position = line.find(prefix)
        if position < 0:
            continue
        try:
            record, _ = decoder.raw_decode(line[position + len(prefix) :].lstrip())
        except json.JSONDecodeError:
            continue
        records.append(record)
    return records


def phase_summary(
    records: list[dict[str, Any]], start_key: str, end_key: str
) -> dict[str, Any]:
    """Aggregate bytes and the global span across all tensor-parallel ranks."""
    valid = [
        record
        for record in records
        if int(record.get("bytes", 0)) > 0
        and int(record.get(end_key, 0)) > int(record.get(start_key, 0))
    ]
    byte_count = sum(int(record["bytes"]) for record in valid)
    start_ns = min((int(record[start_key]) for record in valid), default=0)
    end_ns = max((int(record[end_key]) for record in valid), default=0)
    seconds = (end_ns - start_ns) / 1e9 if end_ns > start_ns else 0.0
    return {
        "records": len(valid),
        "worker_ids": sorted(
            {
                int(record["worker_id"])
                for record in valid
                if record.get("worker_id") is not None
            }
        ),
        "bytes": byte_count,
        "gib": byte_count / GIB,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "seconds": seconds,
        "gib_s": byte_count / GIB / seconds if seconds else 0.0,
    }


def physical_read_summary(path: Path, seconds: float) -> dict[str, Any]:
    """Aggregate RAID reads, preferring member counters over the md counter."""
    if not path.exists():
        return {
            "member_count": 0,
            "counter_source": None,
            "read_bytes": 0,
            "gib_s_over_e2e_span": 0.0,
        }
    rows = [line.split() for line in path.read_text().splitlines()[1:]]
    member_rows = [row for row in rows if len(row) >= 4 and row[0].startswith("nvme")]
    md_rows = [row for row in rows if len(row) >= 4 and row[0].startswith("md")]
    member_read_bytes = sum(int(row[3]) for row in member_rows)
    md_read_bytes = sum(int(row[3]) for row in md_rows)
    read_bytes = member_read_bytes if member_read_bytes > 0 else md_read_bytes
    return {
        "member_count": len(member_rows),
        "members": [row[0] for row in member_rows],
        "counter_source": "nvme_members" if member_read_bytes > 0 else "md",
        "member_read_bytes": member_read_bytes,
        "md_read_bytes": md_read_bytes,
        "read_bytes": read_bytes,
        "read_gib": read_bytes / GIB,
        # The counters bracket the whole setup+replay batch, so this is only a
        # corroborating estimate. The structured logical markers define E2E BW.
        "gib_s_over_e2e_span": read_bytes / GIB / seconds if seconds else 0.0,
    }


def summarize(
    run_dir: Path, engine: str, tp_size: int, io_mode: str = "odirect"
) -> dict[str, Any]:
    """Build the comparable result and its validity gates."""
    server_log = run_dir / "server.log"
    errors: list[str] = []

    if engine == "vllm-lmcache":
        storage_records = marker_records(server_log, "LOCAL_DISK_READ_METRICS")
        storage = phase_summary(storage_records, "start_ns", "end_ns")
        transfer_records = marker_records(server_log, "LMCACHE_SSD_GPU_METRICS")
        transfer = phase_summary(
            transfer_records, "transfer_start_ns", "transfer_end_ns"
        )
        endpoint = "LMCache retrieve start -> GPU KV placement complete"
        odirect_active = bool(storage_records) and all(
            record.get("use_odirect") is True for record in storage_records
        )
    else:
        storage_records = marker_records(server_log, "SGLANG_STORAGE_READ_METRICS")
        storage = phase_summary(storage_records, "start_ns", "end_ns")
        h2d_records = marker_records(server_log, "SGLANG_HICACHE_H2D_METRICS")
        h2d = phase_summary(h2d_records, "start_ns", "end_ns")
        start_ns = storage["start_ns"]
        end_ns = h2d["end_ns"]
        seconds = (end_ns - start_ns) / 1e9 if end_ns > start_ns else 0.0
        transfer = {
            "records": h2d["records"],
            "worker_ids": h2d["worker_ids"],
            "bytes": h2d["bytes"],
            "gib": h2d["gib"],
            "start_ns": start_ns,
            "end_ns": end_ns,
            "seconds": seconds,
            "gib_s": h2d["bytes"] / GIB / seconds if seconds else 0.0,
            "h2d_only": h2d,
        }
        endpoint = "first Mooncake SSD get start -> final GPU H2D completion"
        client_text = (run_dir / "client.log").read_text(errors="replace")
        odirect_active = "[UringFile] O_DIRECT mode enabled" in client_text

    if storage["bytes"] <= 0:
        errors.append("no logical SSD read bytes")
    if transfer["bytes"] <= 0 or transfer["seconds"] <= 0:
        errors.append("no complete SSD-to-GPU transfer interval")
    byte_ratio = storage["bytes"] / transfer["bytes"] if transfer["bytes"] > 0 else 0.0
    if not 0.99 <= byte_ratio <= 1.01:
        errors.append(
            f"logical SSD bytes do not cover the complete GPU transfer (ratio={byte_ratio:.6f})"
        )
    if len(transfer["worker_ids"]) != tp_size:
        errors.append(
            f"expected {tp_size} TP workers, saw {len(transfer['worker_ids'])}"
        )
    expected_odirect = io_mode == "odirect"
    if odirect_active != expected_odirect:
        errors.append(
            f"runtime I/O mode mismatch: expected {io_mode}, odirect_active={odirect_active}"
        )

    physical = physical_read_summary(
        run_dir / "block-stat-delta.txt", float(transfer["seconds"])
    )
    if physical["member_count"] != 4:
        errors.append(f"expected 4 RAID0 NVMe members, saw {physical['member_count']}")
    if physical["read_bytes"] <= 0:
        errors.append("four-member RAID0 has no md/member read delta")
    physical_to_logical_ratio = (
        physical["read_bytes"] / storage["bytes"] if storage["bytes"] > 0 else 0.0
    )
    return {
        "schema_version": 1,
        "engine": engine,
        "tp_size": tp_size,
        "io_mode": io_mode,
        "valid": not errors,
        "errors": errors,
        "bandwidth_definition": endpoint,
        "odirect_runtime_evidence": odirect_active,
        "logical_ssd_to_gpu_byte_ratio": byte_ratio,
        "ssd_to_gpu_end_to_end": transfer,
        "logical_ssd_read": storage,
        "physical_raid0_read": physical,
        "physical_to_logical_read_ratio": physical_to_logical_ratio,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--engine",
        choices=("vllm-lmcache", "sglang-mooncake"),
        required=True,
    )
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--io-mode", choices=("odirect", "buffered"), default="odirect")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.run_dir, args.engine, args.tp_size, args.io_mode)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if not result["valid"]:
        raise SystemExit("invalid SSD-to-GPU result: " + "; ".join(result["errors"]))


if __name__ == "__main__":
    main()
