"""Collect matched pairs for one storage mode. The two runs share an output root."""

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ckv_service import scratch_pool
from devices import disk_device

HERE = Path(__file__).resolve().parent


def native(exe, io_config, qd, full, seed, log):
    ids = list(range(1024))
    random.Random(seed).shuffle(ids)
    with tempfile.TemporaryDirectory() as tmp:
        cfg = json.loads(io_config.read_text())
        if (
            cfg["capacity"] != 4096
            or cfg["block_bytes"] != 1 << 20
            or cfg["ranks"] != 1
        ):
            raise ValueError("Figure 11 requires 4096 x 1 MiB blocks on one rank")
        cfg["capacity"] = 2048 if full else 4096
        profile = Path(tmp) / "io.json"
        profile.write_text(json.dumps(cfg))
        with scratch_pool(
            exe.with_name("ckv-meta"), profile, log, os.environ
        ) as socket:
            raw = subprocess.check_output(
                [exe, profile, socket, str(qd), str(int(full))],
                text=True,
                input=" ".join(map(str, ids)),
                timeout=120,
            )
    r = json.loads(raw.splitlines()[-1])
    rate = sum(b["write_mib"] for b in r["bins"]) / 4
    r.update(
        read_gib_s=sum(r["slot_counts"]) / 4096,
        write_mib_s=rate,
        valid=(
            min(r["slot_counts"]) > 0
            and r["peak_outstanding"] == qd
            and abs(rate - 16) <= 0.8
            and all(
                b["write_mib"] > 0 and (b["victims"] > 0) == full for b in r["bins"]
            )
        ),
    )
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["cascadekv", "disk"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--io-config", type=Path, default=HERE / "io.json")
    parser.add_argument("--raid", type=Path, default=os.getenv("RAID_MOUNT") or None)
    parser.add_argument("--build", type=Path, default=HERE.parents[1] / "build")
    parser.add_argument(
        "--pairs",
        type=int,
        default=100,
        help="valid pairs per concurrency (default %(default)s for P99)",
    )
    parser.add_argument(
        "--extra-pairs",
        type=int,
        default=50,
        help="retry budget per concurrency (default %(default)s)",
    )
    args = parser.parse_args()
    if args.pairs < 1 or args.extra_pairs < 0:
        parser.error("need positive pairs and nonnegative extra-pairs")
    if args.backend == "disk" and args.raid is None:
        parser.error("set RAID_MOUNT or pass --raid")
    out = args.root / (args.backend + "-1")
    out.mkdir(parents=True, exist_ok=False)
    if args.backend == "cascadekv":
        exe = args.build.resolve() / "ckv-evict"
    else:
        os.environ["LMCACHE_TRACK_USAGE"] = "false"
        from disk import run

        dev = disk_device(args.raid)
    qds = [1, 2, 4, 8, 16, 32, 64]
    accepted = dict.fromkeys(qds, 0)
    for seed in range(args.pairs + args.extra_pairs):
        random.Random(20261210 + seed).shuffle(qds)
        for q in qds:
            if accepted[q] == args.pairs:
                continue
            rows = []
            for full in (False, True) if (seed + q.bit_length()) % 2 else (True, False):
                if args.backend == "cascadekv":
                    row = native(
                        exe,
                        args.io_config,
                        q,
                        full,
                        seed,
                        out / f"q{q}-s{seed}-f{int(full)}-meta.log",
                    )
                else:
                    row = run(args.raid, dev, q, full, seed)
                row.update(
                    backend=args.backend, mib=1, qd=q, seed=seed, full=full, rate=16
                )
                (out / f"r16-q{q}-s{seed}-f{int(full)}.json").write_text(
                    json.dumps(row, indent=2) + "\n"
                )
                rows.append(row)
            accepted[q] += int(all(r["valid"] for r in rows))
            print(f"seed={seed} QD={q} accepted={accepted[q]}/{args.pairs}", flush=True)
        if min(accepted.values()) == args.pairs:
            break
    coverage = [
        dict(qd=q, rate=16, pairs=v, target=args.pairs)
        for q, v in sorted(accepted.items())
    ]
    (out / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    if min(accepted.values()) < args.pairs:
        raise SystemExit("incomplete pairs, inspect individual per-second counters")


if __name__ == "__main__":
    main()
