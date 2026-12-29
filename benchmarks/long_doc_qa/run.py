# SPDX-License-Identifier: Apache-2.0
"""Run one Long Doc QA S3 case on a dedicated GPU with persistent storage."""

import argparse
import contextlib
import fcntl
import json
import os
import re
import shutil
import signal
import socket
import subprocess as sp
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from monitor import Gi, arguments, cg, mem, urlget, write
from phases import configure, inspect, prepare_pool, service_profile
from report import report

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parents[1] / "examples"
MODELS = {"qwen": "qwen2.5-14b", "deepseek": "deepseek-v2-lite"}
SYSTEMS = {"cascadekv": "ck", "lmcache": "lm", "fast_file": "sg"}


def read(p):
    return json.loads(p.read_text())


def staging_budget(out, io):
    # Use the service's resolved total, including shared buffers. Older
    # binaries only expose explicit budgets through the input profile.
    log = (out / "meta.log").read_text(errors="replace")
    match = re.search(r"^CascadeKV staging_budget_bytes=(\d+) ", log, re.M)
    if match:
        return int(match[1])
    return io["staging_gib"] * Gi if "staging_gib" in io else None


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
    a = parser.parse_args()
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
    return a


def plan(a, out, b, baseline, port):
    m = a.model
    model = str(a.model_dir)
    pool = a.pool_dir or a.ssd_dir / out.name
    url = f"http://127.0.0.1:{port}"
    meta = None
    files = {}
    env = {}
    common = [
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--served-model-name",
        m,
    ]
    if b == "sg":
        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            model,
            "--tp-size",
            "1",
            "--mem-fraction-static",
            "0.93",
            "--context-length",
            "33024",
            "--max-running-requests",
            "64",
            "--disable-prefill-cuda-graph",
            "--disable-decode-cuda-graph",
            "--disable-overlap-schedule",
            "--attention-backend",
            "triton",
            "--chunked-prefill-size",
            "8192",
            "--page-size",
            "256",
            "--enable-metrics",
            "--enable-cache-report",
        ] + common
        if not baseline:
            cmd[1:3] = [str(HERE / "sg_entry.py")]
            env["SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR"] = str(pool)
            cmd += [
                "--enable-hierarchical-cache",
                "--hicache-storage-backend",
                "fast_file",
                "--hicache-host-memory-mode",
                "cache",
                "--hicache-size",
                str(39 * Gi / 1e9),
                "--hicache-write-policy",
                "write_through",
                "--hicache-storage-prefetch-policy",
                "wait_complete",
                "--hicache-mem-layout",
                "page_first_direct",
                "--hicache-io-backend",
                "direct",
                "--hicache-storage-backend-extra-config",
                json.dumps({"read_workers": 32, "max_size": 512 * Gi}),
            ]
    else:
        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            model,
            "--tensor-parallel-size",
            "1",
            "--gpu-memory-utilization",
            "0.93",
            "--max-model-len",
            "33024",
            "--max-num-seqs",
            "64",
            "--enforce-eager",
            "--enable-prefix-caching",
            "--no-async-scheduling",
            "--block-size",
            "16",
            "--enable-prompt-tokens-details",
            "--disable-uvicorn-access-log",
        ] + common
        if not baseline:
            if b == "ck":
                example = EXAMPLES / MODELS[m]
                io = service_profile(a, read(example / "benchmark.json")["io"], pool)
                files["io.json"] = io
                meta = [
                    str(a.ckv_prefix / "bin/ckv-meta"),
                    str(out / "io.json"),
                    str(out / "meta.sock"),
                ]
                kv = read(example / "connector.json")
                kv["kv_connector_extra_config"].update(
                    io_config=str(out / "io.json"),
                    metadata_socket=str(out / "meta.sock"),
                    cache_namespace="ae-qwen2.5" if m == "qwen" else "ae-deepseek",
                )
            else:
                files["lmcache.yaml"] = {
                    "chunk_size": 256,
                    "local_cpu": True,
                    "max_local_cpu_size": 48,
                    "use_layerwise": False,
                    "save_unfull_chunk": True,
                    "py_enable_gc": False,
                    "local_disk": "file://" + str(pool),
                    "max_local_disk_size": 512,
                    "extra_config": {
                        "use_odirect": True,
                        "save_only_first_rank": False,
                    },
                    "lookup_server_worker_ids": [0],
                }
                env["LMCACHE_CONFIG_FILE"] = str(out / "lmcache.yaml")
                kv = {"kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both"}
            cmd += ["--kv-transfer-config", json.dumps(kv)]
    return {
        "cmd": cmd,
        "meta": meta,
        "files": files,
        "env": env,
        "backend": b,
        "baseline": baseline,
        "url": url,
    }


def start(out, cmd, log, env, a):
    # Enroll only the server and its descendants, never the load generator.
    wrapper = [
        "bash",
        "-ec",
        'echo "$$" > "$LONGQA_CGROUP/cgroup.procs"; exec "$@"',
        "longqa",
        "numactl",
        f"--cpunodebind={a.numa_node}",
        f"--membind={a.numa_node}",
    ]
    with (out / log).open("w") as stream:
        return sp.Popen(
            wrapper + cmd,
            cwd=out,
            env=env,
            stdout=stream,
            stderr=sp.STDOUT,
            start_new_session=True,
        )


def stop(p):
    if p is None:
        return
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(60)
        except sp.TimeoutExpired:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(35)
            except sp.TimeoutExpired:
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGKILL)
                p.wait(10)


def setlimit(n):
    if cg("cgroup.procs"):
        raise RuntimeError("memory cgroup occupied")
    limit = Path(os.environ["LONGQA_CGROUP"]) / "memory.limit_in_bytes"
    limit.write_text(str(n))
    if int(limit.read_text()) != n:
        raise RuntimeError("unexpected cgroup memory limit")


@contextlib.contextmanager
def serve(a, out, b, baseline, limit):
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    launch = plan(a, out, b, baseline, port)
    url = launch["url"]
    out.mkdir()
    write(out / "launch.json", launch)
    for name, data in launch["files"].items():
        write(out / name, data)
    env = os.environ.copy()
    for key in ("LMCACHE_CONFIG_FILE", "SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR"):
        env.pop(key, None)
    env.update(launch["env"])
    env.update(
        AE_BANDWIDTH_DIR=str(out),
        OMP_NUM_THREADS="4",
        VLLM_NO_USAGE_STATS="1",
        HF_HUB_OFFLINE="1",
        LMCACHE_TRACK_USAGE="false",
    )
    if b == "ck":
        for k, path in [
            ("PYTHONPATH", a.ckv_prefix),
            ("LD_LIBRARY_PATH", a.ckv_prefix / "cascadekv"),
        ]:
            env[k] = str(path) + (os.pathsep + env[k] if env.get(k) else "")
    setlimit(limit)
    mp = ep = None
    with tempfile.TemporaryDirectory(prefix="ld.", dir="/tmp") as rpc:
        env["VLLM_RPC_BASE_PATH"] = rpc
        try:
            if launch["meta"]:
                mp = start(out, launch["meta"], "meta.log", env, a)
                for i in range(240):
                    if mp.poll() is not None:
                        raise RuntimeError("meta exited")
                    if (out / "meta.sock").is_socket():
                        break
                    time.sleep(1)
                else:
                    raise TimeoutError("meta did not start")
            ep = start(out, launch["cmd"], "engine.log", env, a)
            for i in range(420):
                if ep.poll() is not None:
                    raise RuntimeError("engine exited: " + str(ep.returncode))
                try:
                    if json.loads(urlget(url + "/v1/models"))["data"]:
                        break
                except (OSError, ValueError, KeyError):
                    # A server still loading the model may not accept connections.
                    time.sleep(1)
                    continue
                time.sleep(1)
            else:
                raise TimeoutError("engine timed out")
            print("READY", out.name, mem(), flush=True)
            yield url
        finally:
            stop(ep)
            stop(mp)
            for i in range(40):
                if not cg("cgroup.procs"):
                    break
                time.sleep(1)

            if cg("cgroup.procs"):
                raise RuntimeError("server processes still running in delegated group")


def measure(a, b, out):
    with serve(a, out, b, True, 50 * Gi) as url:
        payload = json.dumps(
            {
                "model": a.model,
                "prompt": "hello " * 1000,
                "temperature": 0,
                "max_tokens": 16,
            }
        ).encode()
        with urllib.request.urlopen(
            urllib.request.Request(
                url + "/v1/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
            ),
            timeout=150,
        ) as resp:
            write(out / "usage.json", json.loads(resp.read())["usage"])
        time.sleep(2)
        samples = []
        for _ in range(6):
            samples.append(mem())
            time.sleep(0.4)
        base = min(x["rss"] + x["shmem"] for x in samples) // 4096 * 4096
        write(out / "baseline.json", {"samples": samples, "base": base})
    return base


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
            if (b != "ck" or not a.profile) and shutil.disk_usage(pool.parent).free < (
                550 if b == "ck" else 140
            ) * Gi:
                raise RuntimeError("insufficient disk space")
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
    if sp.check_output(
        [
            "nvidia-smi",
            "-i",
            str(a.gpu),
            "--query-compute-apps=pid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip():
        raise RuntimeError("GPU occupied")
    if a.phase == "query":
        before = prepare_pool(tool, io, a.phase)
    a.output.mkdir(parents=True, exist_ok=True)
    base = measure(a, b, a.output / ("base-" + out.name))
    if b != "ck":
        pool.mkdir()
    elif a.phase != "query":
        before = prepare_pool(tool, io, a.phase)
    with serve(a, out, b, False, base + 50 * Gi) as url:
        write(
            out / "budget.json",
            {
                "base": base,
                "limit": base + 50 * Gi,
                "backend_pool": staging_budget(out, io)
                if io
                else (39 if b == "sg" else 48) * Gi,
                "allowance": 50 * Gi,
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
    write(out / "result.json", report([out], require_status=False))
    out.with_suffix(".rc").write_text("0")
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
                    "backend": a.backend,
                    "baseline": plan(a, a.output / ("base-" + out.name), b, True, 8000),
                    "service": plan(a, out, b, False, 8001),
                    "client": arguments(a.model, "http://127.0.0.1:8001"),
                    "devices": a.devices,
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
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=str(a.gpu),
        PYTHONHASHSEED="0",
        OPENAI_API_KEY="local",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
    )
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


if __name__ == "__main__":
    main()
