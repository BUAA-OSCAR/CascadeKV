# SPDX-License-Identifier: Apache-2.0
"""Run one Long Doc QA S3 case on a dedicated GPU with persistent storage."""

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess as sp
import sys
import time
from pathlib import Path

from ..common import GIB, write
from ..common.accelerator import check_devices, select_devices
from .launch import HERE, MODELS, SYSTEMS, plan
from .monitor import arguments, cg
from .phases import capacity_plan, configure, inspect, prepare_pool
from .results import report
from .service import measure, serve, setlimit, stop


def staging_budget(out, io):
    # Use the service's resolved total, including shared buffers. Older
    # binaries only expose explicit budgets through the input profile.
    log = (out / "meta.log").read_text(errors="replace")
    match = re.search(r"^CascadeKV staging_budget_bytes=(\d+) ", log, re.M)
    if match:
        return int(match[1])
    return io["staging_gib"] * GIB if "staging_gib" in io else None


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["full", "fill", "query"], default="full")
    parser.add_argument(
        "--backend",
        choices=["io_uring", "spdk"],
        help="Defaults to profile backend or io_uring",
    )
    parser.add_argument(
        "--io-config", type=Path, help="TP=1 service io.json, required for SPDK"
    )
    parser.add_argument("--pool-name", help="Named pool in an existing SPDK store")
    parser.add_argument("--pool-dir", type=Path, help="Exact io_uring pool directory")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument(
        "--model-dir", type=Path, help="Local weights folder containing config.json"
    )
    parser.add_argument("--output", type=Path, help="Parent for the new case and its baseline")
    parser.add_argument("--ssd-dir", type=Path, help="Existing directory on the measured SSD")
    parser.add_argument(
        "--devices",
        nargs="+",
        help="Linux block names, measured device first, optional RAID members next",
    )
    parser.add_argument("--cgroup", type=Path, help="Empty delegated cgroup v1 memory directory")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--numa-node", type=int, default=1)
    parser.add_argument("--cores", nargs=2, type=int, metavar=("IO", "SNAPSHOT"))
    parser.add_argument(
        "--client-python", default=sys.executable, help="Python with openai and pandas"
    )
    parser.add_argument("--ckv-prefix", type=Path, default=os.getenv("CKV_PREFIX"))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview without starting services or writing files",
    )
    parser.add_argument("--rocm", action="store_true", help="Use HIP vLLM and an AMD GPU")
    a = parser.parse_args()
    if a.rocm and a.system != "cascadekv":
        parser.error("--rocm requires --system cascadekv")
    configure(a, parser)
    a.override_cores = a.cores is not None
    a.cores = a.cores or [48, 49]
    if not a.dry_run:
        required = ["model_dir", "output", "cgroup"]
        if a.system != "cascadekv":
            required += ["ssd_dir", "devices"]
        for key in required:
            if not getattr(a, key):
                parser.error("missing --" + key.replace("_", "-"))
        if a.system == "cascadekv" and not a.ckv_prefix:
            parser.error("set CKV_PREFIX or --ckv-prefix")
    a.model_dir = (a.model_dir or Path("/models") / MODELS[a.model]).resolve()
    a.ssd_dir = (a.ssd_dir or Path("/mnt/ssd")).resolve()
    a.output = (a.output or Path("/tmp/longqa")).resolve()
    a.devices = a.devices or []
    if len(set(a.devices)) != len(a.devices) or any(
        Path(x).name != x or x in (".", "..") or "," in x for x in a.devices
    ):
        parser.error("use distinct block device names")
    if min(a.gpu, a.numa_node, *a.cores) < 0 or len(set(a.cores)) != 2:
        parser.error("invalid placement")
    a.ckv_prefix = (a.ckv_prefix or Path("/opt/cascadekv")).resolve()
    try:
        a.capacity_plan = capacity_plan(a) if a.system == "cascadekv" else None
    except (ValueError, OSError) as error:
        parser.error(str(error))
    return a


def run(a, b, out):
    pool = a.pool_dir or a.ssd_dir / out.name
    io = plan(a, out, b, False, 0)["files"].get("io.json")
    tool = a.ckv_prefix / "bin/ckv-pool"
    if (
        out.exists()
        or out.with_suffix(".rc").exists()
        or (a.output / ("base-" + out.name)).exists()
    ):
        raise FileExistsError("Use a fresh result directory for each invocation")
    if not (a.model_dir / "config.json").is_file():
        raise FileNotFoundError(a.model_dir / "config.json")
    if a.backend != "spdk":
        if pool.resolve() in (a.output, *a.output.parents) or a.output == a.ssd_dir:
            raise ValueError("Use separate output and SSD directories")
        if a.phase == "query":
            if not (pool / "layout").is_file():
                raise FileNotFoundError(f"No existing io_uring pool at {pool}")
        else:
            if pool.exists():
                raise FileExistsError(
                    f"Pool already exists: {pool}. Use --phase query to reuse it."
                )
            if not pool.parent.is_dir():
                raise FileNotFoundError(pool.parent)
            required = a.capacity_plan["free_gib"] if b == "ck" else 140
            free = shutil.disk_usage(pool.parent).free
            if free < required * GIB:
                raise RuntimeError(
                    f"insufficient disk space at {pool.parent}: "
                    f"need {required} GiB, have {free / GIB:.2f} GiB"
                )
    if b == "ck" and len(os.fsencode(out / "meta.sock")) >= 108:
        raise ValueError("Choose a shorter path for the metadata socket")
    for dev in a.devices:
        (Path("/sys/class/block") / dev / "stat").read_text()
    if a.devices:
        device = (pool if a.phase == "query" else pool.parent).stat().st_dev
        mounted = f"{os.major(device)}:{os.minor(device)}"
        if (
            Path("/sys/class/block") / a.devices[0] / "dev"
        ).read_text().strip() != mounted:
            raise ValueError("First --devices entry must back the SSD directory")
    if b == "ck" and (a.phase != "full" or a.backend == "spdk") and not tool.is_file():
        raise FileNotFoundError(
            f"Missing {tool}. Check --ckv-prefix or reinstall CascadeKV for {a.backend}."
        )
    env = os.environ.copy()
    if a.rocm:
        env["PYTHONPATH"] = str(a.ckv_prefix) + os.pathsep + env.get("PYTHONPATH", "")
        env["LD_LIBRARY_PATH"] = (
            str(a.ckv_prefix / "cascadekv") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        )
    a.gpu_model, = check_devices(env, str(a.gpu), a.rocm)
    if a.phase == "query":
        before = prepare_pool(tool, io, a.phase)
    a.output.mkdir(parents=True, exist_ok=True)
    base = measure(a, b, a.output / ("base-" + out.name))
    if b != "ck":
        pool.mkdir()
    elif a.phase != "query":
        before = prepare_pool(tool, io, a.phase)
    with serve(a, out, b, False, base + 50 * GIB) as url:
        write(
            out / "budget.json",
            {
                "base": base,
                "limit": base + 50 * GIB,
                "backend_pool": staging_budget(out, io)
                if io
                else (39 if b == "sg" else 48) * GIB,
                "allowance": 50 * GIB,
            },
        )
        cmd = [
            a.client_python,
            "-uB",
            str(HERE / "client.py"),
            a.model,
            b,
            url,
            a.phase,
        ]
        with (out / "client.log").open("w") as output:
            p = sp.Popen(cmd, stdout=output, stderr=sp.STDOUT, cwd=out, start_new_session=True)
            try:
                t0 = time.monotonic()
                while p.poll() is None:
                    if not cg("cgroup.procs"):
                        raise RuntimeError("empty group, server crashed")
                    if time.monotonic() - t0 > 5100:
                        raise TimeoutError("client timeout")
                    time.sleep(2)
                if p.returncode:
                    raise RuntimeError("client failed " + str(p.returncode))
            finally:
                stop(p)

    if b == "ck" and (a.phase != "full" or a.backend == "spdk"):
        after = inspect(tool, io)
        write(out / "pool.json", {"committed_before": before, "committed_after": after})


def run_case(a, b, out, group):
    fd = os.open(group, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if cg("cgroup.procs") or any(p.is_dir() for p in group.iterdir()):
            raise RuntimeError("Use an empty leaf cgroup")
        previous = int(cg("memory.limit_in_bytes"))
        try:
            run(a, b, out)
        finally:
            if int(cg("memory.limit_in_bytes")) != previous:
                setlimit(previous)
    finally:
        os.close(fd)

    # The reporter trusts the sibling .rc. Publish it only after cleanup,
    # limit restoration, lock release and validation have all succeeded.
    write(out / "result.json", report([out], require_status=False))
    marker = out / ".rc.tmp"
    marker.write_text("0")
    marker.replace(out.with_suffix(".rc"))
    print(out / "result.json")


def main():
    a = options()
    b = SYSTEMS[a.system]
    out = a.output / f"{a.model}-{b}"
    if a.dry_run:
        print(
            json.dumps(
                {
                    "phase": a.phase,
                    "capacity_plan": a.capacity_plan,
                    "backend": a.backend,
                    "baseline": plan(a, a.output / ("base-" + out.name), b, True, 8000),
                    "service": plan(a, out, b, False, 8001),
                    "client": arguments(a.model, "http://127.0.0.1:8001"),
                    "devices": a.devices,
                    "accelerator": "hip" if a.rocm else "cuda",
                    "gpu": a.gpu,
                    "numa_node": a.numa_node,
                },
                indent=2,
            )
        )
        return
    if not __debug__:
        raise RuntimeError("Run without -O to enable validation")
    group = a.cgroup.resolve(strict=True)
    root = Path("/sys/fs/cgroup/memory").resolve()
    if (
        group == root
        or root not in group.parents
        or not (group / "memory.limit_in_bytes").is_file()
    ):
        raise ValueError("Use a dedicated child of the cgroup v1 memory controller")
    os.umask(0o077)
    os.environ.update(
        LONGQA_CGROUP=str(group),
        LONGQA_DEVICES=",".join(a.devices),
        PYTHONHASHSEED="0",
        OPENAI_API_KEY="local",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
    )
    select_devices(os.environ, str(a.gpu), a.rocm)
    run_case(a, b, out, group)


if __name__ == "__main__":
    main()
