# SPDX-License-Identifier: Apache-2.0
"""Manage the local chat server and extract vLLM request timings."""

import json
import math
import re
import sys
import urllib.request

from ..common import bandwidth
from ..common.metrics import tpot_ms
from ..common.processes import check_cpu_affinity, port_open, process, wait_for
from . import client, dataset

REQUEST = re.compile(r"online-ae-(?:populate|measure)-s\d{5}-t\d{2,}")
MARKER = "[ONLINE_REQUEST_METRICS] "


def validate(source, port):
    dataset.check_source(source)
    if port_open(port):
        raise RuntimeError(f"port {port} in use")


def server(options, port):
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        "ae",
        "--default-chat-template-kwargs",
        '{"enable_thinking":false}',
    ]
    for name, value in options.items():
        flag = name.replace("_", "-")
        if isinstance(value, bool):
            command.append(("--" if value else "--no-") + flag)
        else:
            command.extend(
                [
                    "--" + flag,
                    json.dumps(value) if isinstance(value, dict) else str(value),
                ]
            )
    return command


def online_rows(log, prompts):
    times = {}
    with log.open(errors="replace") as f:
        for line in f:
            if MARKER not in line:
                continue
            data, _ = json.JSONDecoder().raw_decode(line.split(MARKER, 1)[1])
            match = REQUEST.search(data["request_id"])
            if not match:
                continue
            key = match.group()
            ms = data["prefill_seconds"] * 1000
            if (
                key in times
                or key not in prompts
                or data["generation_tokens"] != 16
                or data["prompt_tokens"] != prompts[key][0]
                or not math.isfinite(ms)
                or ms <= 0
            ):
                raise ValueError(f"invalid vLLM timing for {key}")
            times[key] = dict(
                request_id=key,
                sha256=prompts[key][1],
                prefill_ms=ms,
                ttft_ms=ms + 1000 * data["queue_seconds"],
                tpot_ms=tpot_ms(data["decode_seconds"], data["generation_tokens"]),
            )
    if times.keys() != prompts.keys():
        raise ValueError(
            f"missing {len(prompts) - len(times)} vLLM timings, check the vLLM patch"
        )
    return [times[k] for k in sorted(times)]


def measure(root, config, env, binding, source, history, port):
    node, mask = binding
    prefix = ["numactl", f"--physcpubind={mask}", f"--membind={node}"]
    if port_open(port):
        raise RuntimeError(f"port {port} in use")
    url = f"http://127.0.0.1:{port}"

    def healthy():
        try:
            with urllib.request.urlopen(url + "/health", timeout=3) as resp:
                return resp.status == 200
        except OSError:
            return False

    log = root / "server.log"
    with process(prefix + server(config, port), log, env) as proc:
        wait_for(proc, healthy, 1200)
        check_cpu_affinity(mask, proc.pid)
        bandwidth.check_mooncake(env)
        endpoint = url + "/v1/chat/completions"
        prompts = client.run(
            endpoint,
            config["model"],
            source, history, root, config["trust_remote_code"],
        )
    return online_rows(log, prompts)
