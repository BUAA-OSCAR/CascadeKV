# SPDX-License-Identifier: Apache-2.0
"""Read cgroup v1 counters for the server process group."""

import json
import os
import urllib.request
from pathlib import Path

Gi = 1024**3


def cg(k):
    return (Path(os.environ["LONGQA_CGROUP"]) / k).read_text().strip()


def mem():
    a = {k: int(v) for k, v in [line.split() for line in cg("memory.stat").splitlines()]}
    return {
        "rss": a["total_rss"],
        "shmem": a["total_shmem"],
        "file": a["total_cache"] - a["total_shmem"],
        "total": a["total_rss"] + a["total_cache"],
        "usage": int(cg("memory.usage_in_bytes")),
        "limit": int(cg("memory.limit_in_bytes")),
        "fail": int(cg("memory.failcnt")),
    }


def urlget(url):
    with urllib.request.urlopen(url, timeout=8) as f:
        return f.read()


def write(p, data):
    Path(p).write_text(json.dumps(data, indent=2) + "\n")


def arguments(model, base):
    num = 16 if model == "qwen" else 100
    return (
        f"--model {model} --base-url {base}/v1 --num-documents {num} "
        "--document-length 32768 --repeat-count 2 --repeat-mode random --shuffle-seed 0 "
        "--max-inflight-requests 4 --output-len 16 --completions --output answers.txt --json-output"
    ).split()
