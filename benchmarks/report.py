# SPDX-License-Identifier: Apache-2.0
"""Check the workload and combine two or more result directories as CSV."""

import argparse
import csv
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.common import read
from benchmarks.common.metrics import summarize


def compare(roots):
    records = []
    reference = None
    for root in roots:
        run = read(root / "run.json")
        engine = read(root / "engine.json")
        connector = engine.pop("kv_transfer_config")
        cfg = read(root / "benchmark.json")
        system = run["system"]
        if system == "cascadekv":
            extra = connector["kv_connector_extra_config"]
            if "stage" in extra:
                raise ValueError(f"Unexpected connector option stage in {root}")
            async_restore = extra.get("async_restore")
            if type(async_restore) is not bool:
                raise ValueError(f"missing or invalid async_restore in {root}")
        else:
            async_restore = read(root / "lmcache.yaml")["enable_async_loading"]
            if async_restore is not False:
                raise ValueError(f"expected synchronous baseline loading in {root}")
        if engine["async_scheduling"] or not engine["enable_prefix_caching"]:
            raise ValueError(f"expected synchronous scheduling and prefix caching in {root}")
        timing = root / "timing.json"
        summary = summarize(read(root / "requests.json"), run["workload"],
                            read(timing) if timing.exists() else None)
        key = (run["model"], run["workload"], run["gpus"], run["numa_node"],
               cfg["io"]["cores"], cfg["io"]["snapshot_core"], engine, summary["inputs"])
        if reference is not None and key != reference:
            raise ValueError(f"model, placement, engine or input tokens differ in {root}")
        reference = key
        data = read(root / "bandwidth.json")
        if sorted(b["phase"] for b in data) != sorted(summary["phases"]):
            raise ValueError(f"incomplete bandwidth phases in {root}")
        for b in data:
            if (b["case"], b["backend"]) != (system, run["backend"]):
                raise ValueError(f"mismatched bandwidth results in {root}")
            phase = b["phase"]
            records.append(dict(model=run["model"], workload=run["workload"],
                                system=system, backend=run["backend"], phase=phase,
                                async_restore=async_restore, read_qd=run.get("read_qd"),
                                pool_name=run.get("pool_name"),
                                **summary["phases"][phase], read_bytes=b["read_bytes"],
                                ssd_gib_s=b["ssd_gib_s"], e2e_gib_s=b["e2e_gib_s"],
                                directory=str(root)))
    if len({r["async_restore"] for r in records if r["system"] == "cascadekv"}) > 1:
        raise ValueError("compare synchronous and asynchronous CascadeKV runs separately")
    # A gain is unambiguous only with one CascadeKV reference per phase.
    for row in records:
        refs = [r["prefill_ms"] for r in records if r["system"] == "cascadekv"
                and r["phase"] == row["phase"]]
        row["cascadekv_gain_pct"] = (
            round(100 * (1 - refs[0] / row["prefill_ms"]), 3)
            if row["system"] != "cascadekv" and len(refs) == 1 else None
        )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    if len(args.runs) < 2:
        parser.error("supply at least two result directories")
    rows = compare(args.runs)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
