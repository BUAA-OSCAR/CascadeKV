"""Check vLLM-Ascend KVCache reuse on a configured SPDK pool or test storage."""

import argparse
from contextlib import ExitStack, nullcontext
import csv
import json
import os
from pathlib import Path
import tempfile
import time

from transformers import AutoConfig
from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig

from cascadekv import _cascadekv as native
from ascend_storage import storage


def shutdown_connector(worker):
    # The connector lives in each TP worker. Close its SPDK channel before
    # the executor terminates worker processes and the metadata service exits.
    from vllm.distributed.kv_transfer.kv_transfer_state import (
        ensure_kv_transfer_shutdown,
    )

    ensure_kv_transfer_shutdown()


def configured_pool(path, ranks, block_bytes, sync):
    if native.DEVICE != "npu" or getattr(native, "TEST_STORAGE", False):
        raise RuntimeError("use the production Ascend build for a configured pool")
    connector = json.loads(path.read_text())
    extra = connector["kv_connector_extra_config"]
    profile = json.loads(Path(extra["io_config"]).read_text())
    if (
        profile.get("backend", "spdk") != "spdk"
        or not profile.get("allow_raw_nvme")
        or len(profile["devices"]) != 1
        or profile["ranks"] != ranks
        or profile["block_bytes"] != block_bytes
        or profile["capacity"] < 30
    ):
        raise ValueError("check the SPDK device, rank count, block size and capacity")
    extra["async_restore"] = not sync
    return KVTransferConfig(**connector)


def run(root, model, ranks, sync, connector=None):
    # Each block holds 256 BF16 tokens across both K and V on this rank.
    cfg = AutoConfig.from_pretrained(model)
    head_dim = (
        getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    )
    block_bytes = (
        cfg.num_hidden_layers
        * 2
        * (cfg.num_key_value_heads // ranks)
        * head_dim
        * 2
        * 256
    )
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

    pool = (
        nullcontext(configured_pool(connector, ranks, block_bytes, sync))
        if connector
        else storage(root, block_bytes, 64, ranks, async_restore=not sync)
    )
    with pool as transfer, ExitStack() as cleanup:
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
        # Reclaim the two staging slots without evicting their keys. The
        # 1 GiB write window holds 21 Qwen2.5-14B or 28 Qwen3-8B blocks.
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
    parser.add_argument(
        "--connector", type=Path, help="SPDK connector JSON for a running ckv-meta"
    )
    parser.add_argument(
        "--out", type=Path, help="new directory for per-rank I/O traces"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable Python assertions to validate the results")
    if args.out:
        args.out.mkdir(parents=True)
        run(args.out.resolve(), args.model, args.tp, args.sync, args.connector)
    else:
        with tempfile.TemporaryDirectory() as directory:
            run(Path(directory), args.model, args.tp, args.sync, args.connector)
    print("PASS vLLM-Ascend", "SPDK NVMe" if args.connector else "test storage")
