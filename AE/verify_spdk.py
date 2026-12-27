#!/usr/bin/env python3
"""Verify the two-GPU, four-SSD CascadeKV case from Figures 7–8."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import bandwidth
from common import read
from devices import AE
from prefill import summarize

CASE = ("qwen2.5", "vllm", "cascadekv")


def verify(root):
    engine = read(root / "engine.json")
    io = read(root / "io.json")
    if (
        engine["tensor_parallel_size"] != 2
        or io["ranks"] != 2
        or len(io["devices"]) != 4
        or len(set(io["devices"])) != 4
    ):
        raise ValueError("expected TP2 on four distinct SSDs")
    results = read(root / "requests.json")
    if (results["model"], results["workload"], results["case"]) != CASE:
        raise ValueError("expected Qwen2.5-14B vLLM results for CascadeKV")
    summary = summarize(results["rows"], "vllm")
    sizes = [int(r[:, 0].sum()) for r, _ in bandwidth.transfers(root, "cascadekv")]
    if not all(sizes):
        raise ValueError("expected SSD reads on both ranks")
    [total] = read(root / "bandwidth.json")
    if (
        total["phase"] != "all"
        or total["read_bytes"] != sum(sizes)
        or not all((total[k] or 0) > 0 for k in ("ssd_gib_s", "e2e_gib_s"))
    ):
        raise ValueError("missing or inconsistent Figure 8 bandwidth")
    print(
        f"PASS  {summary['requests']} requests  "
        f"rank 0/1 read {sizes[0] / bandwidth.GIB:.2f}/{sizes[1] / bandwidth.GIB:.2f} GiB  "
        f"SSD {total['ssd_gib_s']:.2f} GiB/s  E2E {total['e2e_gib_s']:.2f} GiB/s"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="preview only (default)")
    mode.add_argument(
        "--allow-raw-nvme",
        action="store_true",
        help="recreate the pool on the four scratch SSDs and run the benchmark",
    )
    mode.add_argument(
        "--check-only",
        type=Path,
        metavar="CASE_DIR",
        help="verify saved results without accessing devices",
    )
    args = parser.parse_args()
    if args.check_only:
        verify(args.check_only)
        return
    command = [sys.executable, AE / "Figure7-8/run.py", *CASE]
    flag = "--allow-raw-nvme" if args.allow_raw_nvme else "--dry-run"
    subprocess.run([*command, flag], check=True)
    if args.allow_raw_nvme:
        verify(Path(os.environ["OUT"], "7-8", *CASE))


if __name__ == "__main__":
    main()
