#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify KVCache reuse with vLLM-Ascend and a running metadata service."""

import argparse
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import time


def shutdown_connector(worker):
    # The connector lives in each TP worker. Close its I/O channel before
    # the executor terminates worker processes and the metadata service exits.
    from vllm.distributed.kv_transfer.kv_transfer_state import (
        ensure_kv_transfer_shutdown,
    )

    ensure_kv_transfer_shutdown()


def check_reuse(model, transfer, root):
    from cascadekv import _cascadekv as native
    from vllm import LLM, SamplingParams

    profile = transfer.kv_connector_extra_config["io_config"]
    ranks, block_bytes, capacity, slots, writers = native.profile_geometry(profile)
    if slots < 2 or capacity < slots + 2:
        raise ValueError("need two staging slots and room for two more stored blocks")
    tokens = native.BLOCK_TOKENS
    os.environ["CASCADEKV_IO_TRACE"] = str(root / "io")

    def counts(rank):
        with (root / f"io.{rank}.csv").open() as trace:
            rows = list(csv.DictReader(trace))
        return {
            kind: sum(int(r["bytes"]) for r in rows if r["kind"] == kind)
            for kind in ("S", "W", "H", "R", "J")
        }

    def await_writes(blocks):
        deadline = time.monotonic() + 30
        while any(counts(r)["W"] < blocks * block_bytes for r in range(writers)):
            if time.monotonic() > deadline:
                raise TimeoutError([counts(r) for r in range(ranks)])
            time.sleep(0.01)

    with ExitStack() as cleanup:
        llm = LLM(
            model=model,
            dtype="bfloat16",
            max_model_len=2048,
            enforce_eager=True,
            async_scheduling=False,
            tensor_parallel_size=ranks,
            max_num_seqs=2,
            gpu_memory_utilization=0.55,
            block_size=128,
            enable_prefix_caching=False,
            kv_transfer_config=transfer,
        )
        cleanup.callback(llm.llm_engine.engine_core.shutdown)
        cleanup.callback(llm.collective_rpc, shutdown_connector)
        params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)

        def generate(start=101, length=2 * tokens + 1):
            prompt = {"prompt_token_ids": list(range(start, start + length))}
            result = llm.generate([prompt], params, use_tqdm=False)
            return list(result[0].outputs[0].token_ids)

        cold = generate()
        await_writes(2)
        staged = generate()
        for rank in range(ranks):
            hit = counts(rank)
            if hit["H"] != 2 * block_bytes or hit["R"] or hit["J"]:
                raise RuntimeError(f"rank {rank} expected two staged blocks, got {hit}")
        # Replace the staging window once, leaving the original keys in storage.
        saved = 2
        while saved < slots + 2:
            n = min(2047 // tokens, slots + 2 - saved)
            generate(2000 + saved, n * tokens + 1)
            saved += n
            await_writes(saved)
        restored = generate()
        print("Output tokens", cold, staged, restored)
        if len(cold) != 8 or cold != staged or cold != restored:
            raise RuntimeError("output tokens differ across the three passes")
        for rank in range(ranks):
            totals = counts(rank)
            print("Rank", rank, "KVCache bytes", totals)
            # MLA may write only on rank 0 and join another rank's SSD read.
            written = saved * block_bytes if rank < writers else 0
            if (
                totals["S"] != written
                or totals["W"] != written
                or totals["H"] != 2 * block_bytes
                or totals["R"] + totals["J"] != 2 * block_bytes
            ):
                raise RuntimeError(f"unexpected I/O counts for rank {rank}: {totals}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="local model directory")
    parser.add_argument("--connector", type=Path, required=True, help="connector.json")
    parser.add_argument("--out", type=Path, required=True, help="new trace directory")
    parser.add_argument("--sync", action="store_true", help="use synchronous restore")
    args = parser.parse_args()

    from cascadekv import _cascadekv as native
    from vllm.config import KVTransferConfig

    if native.DEVICE != "npu":
        parser.error("install CascadeKV with the Ascend backend")
    connector = json.loads(args.connector.read_text())
    extra = connector["kv_connector_extra_config"]
    if args.sync:
        extra["async_restore"] = False
    args.out.mkdir(parents=True)
    check_reuse(args.model, KVTransferConfig(**connector), args.out.resolve())
    print("PASS vLLM-Ascend KVCache reuse")


if __name__ == "__main__":
    main()
