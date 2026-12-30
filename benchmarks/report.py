# SPDX-License-Identifier: Apache-2.0
"""Check the workload and combine two or more result directories as CSV."""

import argparse
import csv
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.common import GIB, read
from benchmarks.common.baselines import MOONCAKE_DISK_LIMITS
from benchmarks.common.config import capacity_gib
from benchmarks.common.metrics import summarize


def conditions(run, root):
    fields = ("cpu_affinity", "initial_cache_state", "initial_committed_blocks")
    if not any(name in run for name in fields):
        return None  # Historical results have no verified placement or cache state.
    mask = run.get("cpu_affinity")
    if not isinstance(mask, str) or not all(cpu.isdecimal() for cpu in mask.split(",")):
        raise ValueError(f"missing or invalid CPU affinity in {root}")
    count = run.get("initial_committed_blocks", 0 if run["system"] != "cascadekv" else None)
    if type(count) is not int or count < 0:
        raise ValueError(f"missing or invalid initial committed block count in {root}")
    if count and (run["backend"] != "spdk" or run.get("create_pool") is not False):
        raise ValueError(f"unexpected populated initial cache in {root}")
    if run.get("initial_cache_state") != ("populated" if count else "cold"):
        raise ValueError(f"inconsistent initial cache state in {root}")
    return mask, count


def check_capacity(root, run, io, engine, profile):
    """Cross-check the requested budget against the generated backend settings."""
    gib = capacity_gib(io)
    ranks = io["ranks"]
    # Older baseline runs can have a fixed disk limit despite a custom benchmark.json.
    recorded = run.get("capacity_gib", gib)
    if (type(recorded) is not int or recorded != gib or run.get("ranks") != ranks
            or engine.get("tensor_parallel_size") != ranks):
        raise ValueError(f"inconsistent SSD capacity or rank count in {root}")
    if run["system"] == "cascadekv":
        actual = read(root / "io.json")
        matches = capacity_gib(actual) == gib and actual["ranks"] == ranks
    elif run["system"] == "lmcache":
        limit = profile.get("max_local_disk_size")
        matches = type(limit) in (int, float) and limit == gib / ranks
    elif run["system"] == "mooncake":
        offload = read(root / "offload.json")
        limit = str(gib * GIB // ranks)
        matches = all(offload.get(key) == limit for key in MOONCAKE_DISK_LIMITS)
    else:
        raise ValueError(f"unknown benchmark system in {root}")
    if not matches:
        raise ValueError(f"backend SSD capacity differs from benchmark.json in {root}")
    return gib


def compare(roots):
    records = []
    reference = None
    reference_conditions = None
    reference_capacity = None
    for root in roots:
        run = read(root / "run.json")
        engine = read(root / "engine.json")
        connector = engine.pop("kv_transfer_config")
        cfg = read(root / "benchmark.json")
        system = run["system"]
        profile = None
        if system == "cascadekv":
            extra = connector["kv_connector_extra_config"]
            if "stage" in extra:
                raise ValueError(f"Unexpected connector option stage in {root}")
            async_restore = extra.get("async_restore")
            if type(async_restore) is not bool:
                raise ValueError(f"missing or invalid async_restore in {root}")
        else:
            profile = read(root / "lmcache.yaml")
            async_restore = profile["enable_async_loading"]
            if async_restore is not False:
                raise ValueError(f"expected synchronous baseline loading in {root}")
        gib = check_capacity(root, run, cfg["io"], engine, profile)
        if reference_capacity is not None and gib != reference_capacity:
            raise ValueError(f"SSD capacity differs in {root} ({gib} vs {reference_capacity} GiB)")
        reference_capacity = gib
        if engine["async_scheduling"] or not engine["enable_prefix_caching"]:
            raise ValueError(f"expected synchronous scheduling and prefix caching in {root}")
        timing = root / "timing.json"
        summary = summarize(read(root / "requests.json"), run["workload"],
                            read(timing) if timing.exists() else None)
        observed = conditions(run, root)
        if reference is not None and observed != reference_conditions:
            raise ValueError(f"CPU affinity or initial cache state differs in {root}")
        reference_conditions = observed
        accelerator = run.get("accelerator", "cuda")
        models = run.get("gpu_models", [])
        key = (accelerator, models, run["model"], run["workload"], run["gpus"], run["numa_node"],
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
                                accelerator=accelerator, gpu_models="|".join(models),
                                system=system, backend=run["backend"], phase=phase,
                                async_restore=async_restore, read_qd=run.get("read_qd"),
                                capacity_gib=gib, cpu_affinity=run.get("cpu_affinity"),
                                pool_name=run.get("pool_name"), create_pool=run.get("create_pool"),
                                initial_cache_state=run.get("initial_cache_state"),
                                initial_committed_blocks=run.get("initial_committed_blocks"),
                                **summary["phases"][phase], read_bytes=b["read_bytes"],
                                ssd_gib_s=b["ssd_gib_s"], e2e_gib_s=b["e2e_gib_s"],
                                directory=str(root)))
    if len({r["async_restore"] for r in records if r["system"] == "cascadekv"}) > 1:
        raise ValueError("compare synchronous and asynchronous CascadeKV runs separately")
    # A gain is unambiguous only with one CascadeKV reference per phase.
    for row in records:
        refs = [r["prefill_ms"] for r in records if r["system"] == "cascadekv"
                and r["phase"] == row["phase"]]
        verified = row["cpu_affinity"] is not None
        row["cascadekv_gain_pct"] = (
            round(100 * (1 - refs[0] / row["prefill_ms"]), 3)
            if verified and row["system"] != "cascadekv" and len(refs) == 1 else None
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
