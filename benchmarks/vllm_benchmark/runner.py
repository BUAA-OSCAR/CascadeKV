# SPDX-License-Identifier: Apache-2.0
"""Generate synthetic prompts and time a single batch on a local vLLM engine."""

import os
import random
import subprocess
import sys
import time
from pathlib import Path

from ..common import ROOT, bandwidth, read, write
from ..common.metrics import token_hash, tpot_ms
from ..common.processes import check_cpu_affinity

VLLM_PROMPT_TOKENS = 100_000


def offline_inputs(prompt_tokens=VLLM_PROMPT_TOKENS):
    rng = random.Random(20260908)
    prompts = []
    for i in range(30):
        child = random.Random(rng.randrange(1 << 62) ^ i)
        prompts.append([child.randrange(1000, 21000) for _ in range(prompt_tokens)])
    order = list(range(30)) * 3
    random.Random(20260903).shuffle(order)
    return prompts, order


def offline(options, prompt_tokens=VLLM_PROMPT_TOKENS):
    from vllm import LLM, SamplingParams

    prompts, order = offline_inputs(prompt_tokens)
    hashes = [token_hash(tokens) for tokens in prompts]
    engine = LLM(**options, disable_log_stats=False)
    bandwidth.check_mooncake(os.environ)
    batch = [{"prompt_token_ids": prompts[i]} for i in order]
    params = SamplingParams(temperature=0, ignore_eos=True, min_tokens=16, max_tokens=16)
    start = time.monotonic_ns()
    outputs = engine.generate(batch, params)
    end = time.monotonic_ns()
    rows = []
    for index, (i, output) in enumerate(zip(order, outputs, strict=True)):
        stats = output.metrics
        tokens = len(output.outputs[0].token_ids)
        if (
            not output.finished
            or tokens != 16
            or stats is None
            or stats.scheduled_ts <= 0
            or output.prompt_token_ids != prompts[i]
        ):
            raise ValueError(f"invalid offline request {index}")
        rows.append(
            dict(
                request_id=f"{index}-{i}",
                sha256=hashes[i],
                prefill_ms=1000 * (stats.first_token_ts - stats.scheduled_ts),
                ttft_ms=1000 * (stats.first_token_ts - stats.queued_ts),
                tpot_ms=tpot_ms(stats.last_token_ts - stats.first_token_ts, tokens),
            )
        )
    return rows, {"all": [start, end]}


def measure(root, env, binding, prompt_tokens):
    """Run the engine in a separate process with the requested NUMA placement."""
    node, mask = binding
    command = [
        "numactl", f"--physcpubind={mask}", f"--membind={node}",
        sys.executable, str(ROOT / "benchmarks/replay.py"), str(root), str(prompt_tokens), mask,
    ]
    with (root / "engine.log").open("w") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return read(root / "offline.json")


def main():
    root = Path(sys.argv[1])
    prompt_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else VLLM_PROMPT_TOKENS
    if len(sys.argv) > 3:
        check_cpu_affinity(sys.argv[3])
    results, timing = offline(read(root / "engine.json"), prompt_tokens)
    write(root / "timing.json", timing)
    write(root / "offline.json", results)


if __name__ == "__main__":
    main()
