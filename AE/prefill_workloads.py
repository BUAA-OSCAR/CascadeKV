"""Prefill workloads for Figures 7–9. Keep both vLLM timing paths in engine time."""

import asyncio
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from array import array
from pathlib import Path

import bandwidth
from Figure2.prepare import prepare

SHAREGPT_SHA256 = "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"
REQUEST = re.compile(r"online-ae-(?:populate|measure)-s\d{5}-t\d{2,}")
MARKER = "[ONLINE_REQUEST_METRICS] "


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
    bandwidth.check_mooncake(os.environ)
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


async def chat(http, url, request_id, messages):
    body = dict(
        model="ae",
        messages=messages,
        temperature=0,
        seed=0,
        min_tokens=16,
        max_tokens=16,
        ignore_eos=True,
        chat_template_kwargs={"enable_thinking": False},
        stream=True,
        stream_options={"include_usage": True},
    )
    reply = []
    count = 0
    async with http.post(
        url, headers={"X-Request-Id": request_id}, json=body
    ) as response:
        response.raise_for_status()
        async for line in response.content:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                if count == 16:
                    return "".join(reply)
                break
            event = json.loads(line[6:])
            if event.get("usage"):
                count = event["usage"]["completion_tokens"]
            for choice in event["choices"]:
                reply.append(choice["delta"].get("content") or "")
    raise ValueError(f"invalid completion for {request_id}")


async def replay(url, tokenizer, sessions, phase, path):
    import aiohttp

    source = dict(
        source_ids=[str(s["id"]) for s in sessions],
        turn_counts=[len(s["user_turns"]) for s in sessions],
    )
    record = not path.exists()
    frozen = source.copy() if record else json.loads(path.read_bytes())
    if any(frozen[k] != v for k, v in source.items()):
        raise ValueError(f"Workload sessions differ from {path}")
    replies = frozen.setdefault("replies", {})
    prompts = {}
    slots = asyncio.Semaphore(64)

    async def session(i, turns):
        async with slots:
            messages = []
            for t, text in enumerate(turns, 1):
                key = f"online-ae-{phase}-s{i:05d}-t{t:02d}"
                messages.append(dict(role="user", content=text))
                ids = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                prompts[key] = (len(ids), token_hash(ids))
                if not record and len(ids) != replies[key][1]:
                    raise ValueError(f"prompt length changed for {key}")
                answer = await chat(http, url, key, messages)
                if record:
                    replies[key] = [answer, len(ids)]
                messages.append(dict(role="assistant", content=replies[key][0]))

    # Late turns must not reuse a connection closed by the server's idle timeout.
    connector = aiohttp.TCPConnector(limit=0, force_close=True)
    async with aiohttp.ClientSession(
        connector=connector,
        timeout=aiohttp.ClientTimeout(total=900),
    ) as http:
        await asyncio.gather(
            *(session(i, s["user_turns"]) for i, s in enumerate(sessions))
        )
    if replies.keys() != prompts.keys():
        raise ValueError(f"incomplete history in {path}")
    if record:
        with path.open("x") as f:
            json.dump(frozen, f)
    return prompts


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


def sharegpt(url, model, source, history, trace_root=None):
    from transformers import AutoTokenizer

    data = prepare(source, 4096)
    if data["source_sha256"] != SHAREGPT_SHA256:
        raise ValueError("unexpected ShareGPT file, check SHA-256")
    sessions = data["sessions"]
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    history.mkdir(parents=True, exist_ok=True)
    prompts = asyncio.run(
        replay(url, tokenizer, sessions, "populate", history / "populate.json")
    )
    time.sleep(10)
    if trace_root is not None:
        (trace_root / "replay_ns.json").write_text(str(time.monotonic_ns()))
    prompts.update(
        asyncio.run(
            replay(url, tokenizer, sessions[:64], "measure", history / "benchmark.json")
        )
    )
    return prompts


if __name__ == "__main__":
    root = Path(sys.argv[1])
    prompt_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else VLLM_PROMPT_TOKENS
    results = offline(json.loads((root / "engine.json").read_bytes()), prompt_tokens)
    (root / "offline.json").write_text(json.dumps(results) + "\n")
