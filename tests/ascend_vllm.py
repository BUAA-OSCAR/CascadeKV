"""Qwen3-8B smoke test for vLLM-Ascend and the volatile storage build."""

import argparse
from contextlib import ExitStack
import csv
import os
from pathlib import Path
import tempfile
import time

from vllm import LLM, SamplingParams
from ascend_storage import storage


def shutdown_connector(worker):
    # The connector lives in each TP worker. Close its SPDK channel before
    # the executor terminates worker processes and the metadata service exits.
    from vllm.distributed.kv_transfer.kv_transfer_state import (
        ensure_kv_transfer_shutdown,
    )

    ensure_kv_transfer_shutdown()


def run(root, model, ranks, sync):
    # 36 layers, two BF16 planes per layer, 8 KV heads, 128 elements per head.
    block_bytes = 36 * 2 * (8 // ranks) * 128 * 2 * 256
    os.environ["CASCADEKV_IO_TRACE"] = str(root / "io")

    def counts(rank):
        with (root / f"io.{rank}.csv").open() as trace:
            rows = list(csv.DictReader(trace))
        return {
            kind: sum(int(r["bytes"]) for r in rows if r["kind"] == kind)
            for kind in ("S", "W", "H", "R")
        }

    def await_writes(blocks):
        deadline = time.monotonic() + 30
        while any(counts(r)["W"] < blocks * block_bytes for r in range(ranks)):
            if time.monotonic() > deadline:
                raise TimeoutError([counts(r) for r in range(ranks)])
            time.sleep(0.01)

    with (
        storage(root, block_bytes, 64, ranks, async_restore=not sync) as transfer,
        ExitStack() as cleanup,
    ):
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

        def generate(start=101, length=513):
            prompt = {"prompt_token_ids": list(range(start, start + length))}
            result = llm.generate([prompt], params, use_tqdm=False)
            return list(result[0].outputs[0].token_ids)

        cold = generate()
        await_writes(2)
        staged = generate()
        for rank in range(ranks):
            hit = counts(rank)
            assert hit["H"] == 2 * block_bytes and hit["R"] == 0, hit
        # Keep both keys live but reclaim their staging slots. The write
        # window holds 28 blocks of 36 MiB, 64 index slots avoid LRU eviction.
        for i in range(4):
            generate(2000 * (i + 1), 7 * 256 + 1)
        await_writes(30)
        restored = generate()
        print("Output tokens", cold, staged, restored)
        assert cold == staged == restored and len(cold) == 8
        for rank in range(ranks):
            totals = counts(rank)
            print("Rank", rank, "KVCache bytes", totals)
            assert totals["H"] == totals["R"] == 2 * block_bytes
            assert totals["W"] == totals["S"] == 30 * block_bytes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--tp", type=int, choices=(1, 2), default=1)
    parser.add_argument("--sync", action="store_true", help="Restore synchronously")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory), args.model, args.tp, args.sync)
