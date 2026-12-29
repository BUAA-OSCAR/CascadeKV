# SPDX-License-Identifier: Apache-2.0
"""Stream multi-turn conversations and preserve reply history across systems."""

import asyncio
import json
import time

from ..common import write
from ..common.metrics import token_hash
from .dataset import REPLAY_SESSIONS, prepare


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
    start = end = None

    async def session(i, turns):
        nonlocal start, end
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
                # All sessions run on the same event loop. Time the first
                # submission through the last complete streaming response.
                if start is None:
                    start = time.monotonic_ns()
                answer = await chat(http, url, key, messages)
                end = time.monotonic_ns()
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
    return prompts, [start, end]


def run(url, model, source, history, trace_root, trust_remote_code=False):
    from transformers import AutoTokenizer

    sessions = prepare(source)
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code)
    history.mkdir(parents=True, exist_ok=True)
    prompts, fill = asyncio.run(
        replay(url, tokenizer, sessions, "populate", history / "populate.json")
    )
    time.sleep(10)
    write(trace_root / "replay_ns.json", time.monotonic_ns())
    repeated, replay_span = asyncio.run(
        replay(url, tokenizer, sessions[:REPLAY_SESSIONS], "measure", history / "benchmark.json")
    )
    write(trace_root / "timing.json", {"fill": fill, "replay": replay_span})
    prompts.update(repeated)
    return prompts
