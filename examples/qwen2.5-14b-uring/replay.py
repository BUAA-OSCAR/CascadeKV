"""Generate vLLM requests and summarize native worker traces for both examples."""

import hashlib
import json
import math
import random
import statistics
import sys
from array import array
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def token_hash(tokens):
    return hashlib.sha256(array("I", tokens)).hexdigest()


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


def tpot_ms(decode_seconds, tokens):
    # The first token ends prefill. Only the remaining tokens span decode.
    return 1000 * decode_seconds / (tokens - 1)


def offline(options, prompt_tokens=VLLM_PROMPT_TOKENS):
    from vllm import LLM, SamplingParams

    prompts, order = offline_inputs(prompt_tokens)
    hashes = [token_hash(tokens) for tokens in prompts]
    engine = LLM(**options, disable_log_stats=False)
    outputs = engine.generate(
        [{"prompt_token_ids": prompts[i]} for i in order],
        SamplingParams(temperature=0, ignore_eos=True, min_tokens=16, max_tokens=16),
    )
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
    return rows


def summarize(rows):
    keys = [(r["request_id"], r["sha256"]) for r in rows]
    if len(rows) != 90 or len({k for k, _ in keys}) != len(rows):
        raise ValueError("expected 90 distinct requests")
    summary = dict(
        requests=len(rows), inputs=hashlib.sha256(json.dumps(keys).encode()).hexdigest()
    )
    for key in ("prefill_ms", "ttft_ms", "tpot_ms"):
        values = [r[key] for r in rows]
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError(f"invalid {key}")
        summary[key] = statistics.mean(values)
    if any(r["ttft_ms"] < r["prefill_ms"] for r in rows):
        raise ValueError("TTFT must include prefill")
    return summary


GIB = 1 << 30


def duration(spans):
    """Length of the union in ns. Skip gaps even inside a restore."""
    import numpy as np

    if not len(spans):
        return 0
    pairs = spans[spans[:, 0].argsort()]
    start, end = pairs.T
    last = np.maximum.accumulate(end)
    return int((last - np.maximum(start, np.r_[0, last[:-1]])).sum())


def load(path):
    import numpy as np

    if path.stat().st_size % 40:
        raise ValueError(f"truncated I/O trace: {path}")
    return np.fromfile(path, dtype="<i8").reshape(-1, 5)


def bandwidth(root, ranks, tpot_ms):
    import numpy as np

    samples = np.vstack([load(root / f"rank-{i}.bin") for i in range(ranks)])
    if not len(samples):
        raise RuntimeError("no SSD read samples, check engine.log")
    sizes, start, end, copy, done = samples.T
    if not np.all((sizes > 0) & (start < end) & (end <= copy) & (copy < done)):
        raise ValueError("invalid native read")
    size = int(sizes.sum())
    reads, gpu = samples[:, 1:3], samples[:, 3:5]
    ssd = duration(reads)
    active = duration(np.vstack((reads, gpu)))
    return dict(
        case="cascadekv",
        phase="all",
        tpot_ms=tpot_ms,
        reads=len(samples),
        read_bytes=size,
        e2e_bytes=size,
        ssd_active_s=ssd / 1e9,
        gpu_active_s=duration(gpu) / 1e9,
        either_active_s=active / 1e9,
        ssd_gib_s=size * 1e9 / (GIB * ssd),
        e2e_gib_s=size * 1e9 / (GIB * active),
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    results = offline(read(root / "engine.json"), int(sys.argv[2]))
    write(root / "offline.json", results)
