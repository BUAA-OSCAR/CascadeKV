#!/usr/bin/env python3
"""Run the SPDK chunk_pipeline example and retain both definitions of speedup."""

import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from devices import spdk_command, spdk_profile

MIB = 2**20
SIZES = {
    48: [1, 2, 4, 8, 16, 48],
    8: [0.25, 0.5, 1, 2, 4, 8],
    24: [0.25, 0.5, 1, 2, 4, 8, 12, 24],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--spdk", type=Path, help="SPDK checkout (default: ./spdk)")
    parser.add_argument(
        "--drives", type=int, nargs="+", choices=(1, 2, 4), default=[1, 2, 4]
    )
    parser.add_argument("--rounds", type=int, default=50)
    args = parser.parse_args()
    if args.rounds < 1 or len(set(args.drives)) != len(args.drives):
        parser.error("positive rounds and unique drive counts required")
    spdk, template = spdk_profile(args.spdk, max(args.drives))
    gpu = os.getenv("AE_GPUS", "0,1").split(",")[0]
    gpu = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    if not gpu.startswith("GPU-") or "\n" in gpu:
        parser.error("expected one GPU UUID")
    if subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader"]
    ).strip():
        raise RuntimeError("benchmark GPU is busy")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    src = Path(__file__).resolve().with_name("chunk_pipeline.c")
    binary = src.parents[2] / "build/chunk_pipeline"
    all_commands = template["subsystems"][0]["config"]
    data = []
    manifest = dict(
        spdk=str(spdk),
        gpu=gpu,
        rounds=args.rounds,
        warmups=2,
        offset=0,
        strip_kib=128,
        binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        commands=[],
    )
    for drives in args.drives:
        cfg = out / f"bdev-{drives}.json"
        commands = [
            c for c in all_commands if c["method"] == "bdev_nvme_attach_controller"
        ][:drives]
        bdev = "Nvme0n1" if drives == 1 else f"Fig10Raid{drives}"
        if drives > 1:
            commands.append(
                dict(
                    method="bdev_raid_create",
                    params=dict(
                        name=bdev,
                        raid_level="0",
                        strip_size_kb=128,
                        base_bdevs=[f"Nvme{i}n1" for i in range(drives)],
                    ),
                )
            )
        cfg.write_text(
            json.dumps(
                dict(subsystems=[dict(subsystem="bdev", config=commands)]), indent=2
            )
        )
        for block, ticks in SIZES.items():
            # Rotate first position across rounds. Each process uses the original serial/pipeline order.
            sizes = [int(n * MIB) for n in ticks]
            ordered = []
            for i in range(2 + args.rounds):
                k = i % len(sizes)
                ordered.extend(sizes[k:] + sizes[:k])
            cmd = [
                *spdk_command(spdk, gpu),
                str(binary),
                "-c",
                str(cfg),
                "-b",
                bdev,
                "-m",
                os.getenv("AE_CORE_MASK", "0x1"),
                "-s",
                "1024",
                "-G",
                "0",
                "-T",
                f"{block}M",
                "--chunk-sizes",
                ",".join(map(str, ordered)),
            ]
            manifest["commands"].append(cmd)
            (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
            log = out / f"{drives}ssd-{block}mib.log"
            with log.open("w") as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
            text = log.read_text()
            if "host_registered=true" not in text:
                raise ValueError(f"check pinned staging buffers in {log}")
            raw = [
                dict(v.split("=", 1) for v in line.split()[1:])
                for line in text.splitlines()
                if line.startswith("chunk_pipeline_result ")
            ]
            if len(raw) != len(ordered):
                raise ValueError(f"incomplete matrix in {log}")
            for i, (r, size) in enumerate(zip(raw, ordered)):
                if (
                    int(r["chunk_size"]) != size
                    or int(r["total_size"]) != block * MIB
                    or r["bdev"] != bdev
                ):
                    raise ValueError(f"unexpected sample in {log}")
                if i >= 2 * len(sizes):
                    data.append(
                        dict(
                            drives=drives,
                            block_mib=block,
                            chunk_mib=size / MIB,
                            round=i // len(sizes) - 2,
                            **r,
                        )
                    )
            print(f"{drives} SSD, {block} MiB complete", flush=True)
    with (out / "samples.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    summarize(data, args.drives, out)


def summarize(data, drives_list, out):
    summary = []
    for drives in drives_list:
        for block, ticks in SIZES.items():
            rows = [
                r for r in data if r["drives"] == drives and r["block_mib"] == block
            ]
            whole = statistics.median(
                float(r["pipeline_ms"]) for r in rows if r["chunk_mib"] == block
            )
            for size in ticks:
                cases = [r for r in rows if r["chunk_mib"] == size]
                med = {
                    k: statistics.median(float(r[k]) for r in cases)
                    for k in (
                        "serial_ms",
                        "pipeline_ms",
                        "serial_ssd_ms",
                        "pipeline_ssd_ms",
                        "pipeline_h2d_ms",
                        "speedup",
                    )
                }
                summary.append(
                    dict(
                        drives=drives,
                        block_mib=block,
                        chunk_mib=size,
                        rounds=len(cases),
                        speedup_vs_whole=whole / med["pipeline_ms"],
                        **med,
                    )
                )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
