"""LongQA server processes and delegated cgroup lifetime."""

import contextlib
import json
import os
import signal
import socket
import subprocess as sp
import tempfile
import time
import urllib.request
from pathlib import Path

from ..common import GIB, write
from ..common.processes import metadata_ready
from .launch import plan
from .monitor import cg, mem, urlget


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
    launch.update(accelerator="hip" if a.rocm else "cuda", gpu_model=a.gpu_model)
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
                        raise RuntimeError(f"metadata exited ({mp.returncode}), see {out / 'meta.log'}")
                    if metadata_ready(out / "meta.sock"):
                        break
                    time.sleep(1)
                else:
                    raise TimeoutError("meta did not start")
            ep = start(out, launch["cmd"], "engine.log", env, a)
            for i in range(420):
                if mp is not None and mp.poll() is not None:
                    raise RuntimeError(f"metadata exited ({mp.returncode}), see {out / 'meta.log'}")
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
            try:
                stop(ep)
            finally:
                early_exit = mp is not None and mp.poll() is not None
                stop(mp)
            for i in range(40):
                if not cg("cgroup.procs"):
                    break
                time.sleep(1)

            if cg("cgroup.procs"):
                raise RuntimeError("server processes still running in delegated group")

        # Only validate shutdown on the success path. Preserve client/startup errors.
        if mp is not None and (early_exit or mp.returncode != 0):
            reason = "exited early" if early_exit else "shutdown failed"
            raise RuntimeError(f"metadata {reason} ({mp.returncode}), see {out / 'meta.log'}")


def measure(a, b, out):
    with serve(a, out, b, True, 50 * GIB) as url:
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
