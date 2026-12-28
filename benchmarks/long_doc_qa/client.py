# SPDX-License-Identifier: Apache-2.0
"""Run the original Long Doc QA generator and timers. Add boundary counters and an idle barrier."""

import asyncio
import hashlib
import json
import os
import runpy
import sys
import threading
import time
from pathlib import Path

from openai.resources.completions import AsyncCompletions

from monitor import arguments, cg, mem, urlget, write

m, b, base = sys.argv[1:]
devices = os.environ["LONGQA_DEVICES"].split(",")
source = Path(__file__).with_name("long_doc_qa.py")
mod = runpy.run_path(str(source))
args = mod["create_argument_parser"]().parse_args(arguments(m, base))
mod["validate_args"](args)
root = mod["main"].__globals__
root.update(completions_mode=True, OUTPUT_FILE="answers.txt", visualize=False, eos_token_id=None)
raw = mod["test_long_document_qa"]
orig = AsyncCompletions.create
invoice = []
phases = ["init", "warmup", "query"]
phase = ""
order = []


async def send(self, *a, **kw):
    prompt = kw["prompt"]
    index = len(order)
    order.append(prompt.split(" ", 1)[0])
    meta = {
        "phase": phase,
        "index": index,
        "doc": order[-1],
        "hash": hashlib.sha256(prompt.encode()).hexdigest(),
    }
    if b == "sg":
        kw["extra_body"] = {"return_cached_tokens_details": True}
    r = await orig(self, *a, **kw)

    async def stream():
        async for part in r:
            if part.usage is not None:
                meta["usage"] = part.usage.model_dump()
            if getattr(part, "sglext", None) is not None:
                meta["sglext"] = part.model_dump()["sglext"]
            if not meta.get("id"):
                meta["id"] = part.id
            yield part
        invoice.append(meta)

    return stream()


AsyncCompletions.create = send


def snapshot():
    disk = {}
    for dev in devices:
        t = list(map(int, Path("/sys/class/block", dev, "stat").read_text().split()))
        disk[dev] = [t[2] * 512, t[6] * 512, t[8]]
    cpu = {}
    io = {}
    for pid in cg("cgroup.procs").split():
        try:
            x = Path("/proc", pid, "stat").read_text().rsplit(")", 1)[1].split()
            cpu[pid] = (int(x[11]) + int(x[12])) / os.sysconf("SC_CLK_TCK")
            r = {
                a: int(v)
                for a, v in (
                    line.split(": ") for line in Path("/proc", pid, "io").read_text().splitlines()
                )
            }
            io[pid] = [r["read_bytes"], r["write_bytes"]]
        except OSError:
            pass
    return {
        "at": time.time(),
        "mono": time.monotonic(),
        "cpu": cpu,
        "proc_io": io,
        "mem": mem(),
        "disk": disk,
    }


def metric(name):
    try:
        Path(name + ".prom").write_bytes(urlget(base + "/metrics"))
    except OSError as e:
        print("metrics", str(e))


def monitor():
    with open("memory.jsonl", "w", buffering=1) as f:
        while not done.is_set():
            f.write(json.dumps([phase, time.time(), mem()]) + "\n")
            done.wait(0.5)


done = threading.Event()
sampler = threading.Thread(target=monitor, daemon=True)
sampler.start()


async def measured(*a, **kw):
    global phase, order, invoice
    phase = phases.pop(0)
    order = []
    invoice = []
    print("PHASE", phase, time.ctime(), flush=True)
    begin = snapshot()
    write(phase + "-before.json", begin)
    out = await raw(*a, **kw)
    end = snapshot()
    write(phase + "-after.json", end)
    write(phase + "-usage.json", sorted(invoice, key=lambda x: x["index"]))
    write(phase + "-times.json", [vars(r) for r in out])
    print(
        "PHASE_DONE",
        phase,
        len(out),
        sum(x.successful for x in out),
        end["mono"] - begin["mono"],
        flush=True,
    )
    if phase == "warmup":
        # Wait outside both timed phases. Observe actual writeback and SSD quiet.
        phase = "drain"
        last = end["disk"][devices[0]][1]
        stable = 0
        for i in range(150):
            await asyncio.sleep(1)
            a = snapshot()
            w = a["disk"][devices[0]][1]
            stable = stable + 1 if w - last < 2**20 and not a["disk"][devices[0]][2] else 0
            if stable >= 5 and i >= 9:
                break
            last = w
        print("DRAIN", i + 1, stable, flush=True)
        write("drain.json", {"seconds": i + 1, "stable": stable})
        if stable < 5:
            raise TimeoutError("SSD did not become idle after warmup")
        metric("warmup")
    return out


root["test_long_document_qa"] = measured
write(
    "parameters.json",
    {
        "args": vars(args),
        "source": str(source),
        "devices": devices,
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    },
)
try:
    asyncio.run(root["main"](args))
    phase = "closing"
    time.sleep(6)
    metric("query")
finally:
    done.set()
    sampler.join()
    AsyncCompletions.create = orig
