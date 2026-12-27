#!/usr/bin/env python3
"""Measure mixed and read-only replays of identical ShareGPT histories on the experimental RAID."""

import argparse
import csv
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import process, read, wait_for, write
from devices import disk_device


def request(url, body):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as response:
        data = json.load(response)
    (choice,) = data["choices"]
    if choice["finish_reason"] != "length" or data["usage"]["completion_tokens"] != 16:
        raise ValueError("incomplete request")
    return choice["message"]["content"]


def measure(args):
    raid = args.raid
    stat = disk_device(raid)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    profile = out / "profile"
    profile.mkdir()
    records = read(args.trace)["sessions"]
    if not 1 <= args.sessions <= len(records):
        raise ValueError("invalid number of sessions")
    sessions = records[: args.sessions]
    device = stat.parent.name

    def snapshot():
        fields = stat.read_text().split()
        return time.monotonic(), int(fields[2]) * 512, int(fields[6]) * 512

    with tempfile.TemporaryDirectory(dir=raid, prefix="fig02-") as cache:
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=os.getenv("AE_GPUS", "0,1"),
            PYTHONHASHSEED="0",
            VLLM_NO_USAGE_STATS="1",
            VLLM_ALLOW_LONG_MAX_MODEL_LEN="1",
            LMCACHE_USE_EXPERIMENTAL="True",
            LMCACHE_TRACK_USAGE="false",
            LMCACHE_CONFIG_FILE=str(profile / "lmcache.yaml"),
        )
        write(
            profile / "lmcache.yaml",
            dict(
                chunk_size=256,
                local_cpu=False,
                max_local_cpu_size=4,
                local_disk="file://" + cache,
                max_local_disk_size=512,
                use_layerwise=False,
                enable_async_loading=False,
                save_unfull_chunk=True,
                extra_config={
                    "use_odirect": True,
                    "local_cpu.pinned_align_bytes": 4096,
                },
            ),
        )
        kv = dict(kv_connector="LMCacheConnectorV1", kv_role="kv_both")
        cmd = [
            "numactl",
            "--cpunodebind=" + args.numa,
            "--membind=" + args.numa,
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            args.model,
            "--dtype",
            "bfloat16",
            "--tensor-parallel-size",
            "2",
            "--enforce-eager",
            "--no-async-scheduling",
            "--trust-remote-code",
            "--cpu-offload-gb",
            "0",
            "--gpu-memory-utilization",
            "0.90",
            "--max-num-seqs",
            "64",
            "--hf-overrides",
            "{}",
            "--kv-transfer-config",
            json.dumps(kv),
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--served-model-name",
            "Qwen2.5-14B",
            "--no-enable-prefix-caching",
            "--max-model-len",
            "100256",
            "--default-chat-template-kwargs",
            '{"enable_thinking":false}',
        ]
        write(
            out / "manifest.json",
            dict(
                server=cmd,
                trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest(),
                sessions=[s["id"] for s in sessions],
                device=device,
                interval_s=args.interval,
                clients=args.clients,
                read_only_method="replay exact saved input histories with lmcache.skip_save",
            ),
        )
        url = f"http://127.0.0.1:{args.port}/v1/chat/completions"

        def healthy():
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{args.port}/health", timeout=1
                ) as r:
                    return r.status == 200
            except OSError:
                return False

        with process(cmd, out / "server.log", env) as server:
            wait_for(server, healthy, 900)
            histories = [[] for _ in sessions]
            totals = {}
            for phase in ("mixed", "readonly"):

                def session(i):
                    history = []
                    for j, text in enumerate(sessions[i]["user_turns"]):
                        if phase == "mixed":
                            history.append(dict(role="user", content=text))
                            histories[i].append(history.copy())
                        body = dict(
                            model="Qwen2.5-14B",
                            messages=histories[i][j],
                            temperature=0,
                            max_tokens=16,
                            ignore_eos=True,
                        )
                        if phase == "readonly":
                            body["kv_transfer_params"] = {"lmcache.skip_save": True}
                        answer = request(url, body)
                        if phase == "mixed":
                            history.append(dict(role="assistant", content=answer))

                sampled = [snapshot()]
                done = threading.Event()

                def sample():
                    while not done.wait(args.interval):
                        sampled.append(snapshot())

                t = threading.Thread(target=sample)
                t.start()
                try:
                    with ThreadPoolExecutor(args.clients) as pool:
                        list(pool.map(session, range(len(sessions))))
                finally:
                    done.set()
                    t.join()
                    sampled.append(snapshot())
                with (out / f"{phase}.csv").open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(
                        (
                            "start_s",
                            "end_s",
                            "read_bytes",
                            "write_bytes",
                            "read_GB_s",
                            "write_GB_s",
                        )
                    )
                    for (a, r0, w0), (b, r1, w1) in zip(sampled, sampled[1:]):
                        w.writerow(
                            (
                                a - sampled[0][0],
                                b - sampled[0][0],
                                r1 - r0,
                                w1 - w0,
                                (r1 - r0) / (b - a) / 1e9,
                                (w1 - w0) / (b - a) / 1e9,
                            )
                        )
                a, r0, w0 = sampled[0]
                b, r1, w1 = sampled[-1]
                totals[phase] = dict(
                    seconds=b - a,
                    read_bytes=r1 - r0,
                    write_bytes=w1 - w0,
                    mean_read_GB_s=(r1 - r0) / (b - a) / 1e9,
                    mean_write_GB_s=(w1 - w0) / (b - a) / 1e9,
                )
                if phase == "mixed":
                    write(out / "histories.json", histories)
                    # Drain asynchronous KV writes, then commit filesystem metadata before replay.
                    time.sleep(5)
                    subprocess.run(["sync", "-f", cache], check=True)
            valid = (
                totals["mixed"]["read_bytes"] > 0
                and totals["mixed"]["write_bytes"] > 0
                and totals["readonly"]["read_bytes"] > 0
                and totals["readonly"]["write_bytes"] == 0
            )
            write(
                out / "summary.json",
                dict(
                    valid=valid,
                    requests_per_pass=sum(map(len, histories)),
                    phases=totals,
                ),
            )
            if not valid:
                raise RuntimeError(
                    "phase I/O gate failed; inspect raw RAID byte counters"
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--model", default=os.getenv("MODEL", "Qwen/Qwen2.5-14B"))
    p.add_argument("--numa", default=os.getenv("AE_NUMA_NODE", "0"))
    p.add_argument("--raid", type=Path, default=os.getenv("RAID_MOUNT") or None)
    p.add_argument("--sessions", type=int, default=64)
    p.add_argument("--clients", type=int, default=64)
    p.add_argument("--port", type=int, default=8162)
    p.add_argument("--interval", type=float, default=0.25)
    args = p.parse_args()
    if args.raid is None:
        p.error("set RAID_MOUNT or pass --raid")
    if args.interval <= 0 or args.clients <= 0:
        p.error("interval and clients must be positive")
    measure(args)
