#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify COREX TP=2 writes and cold-process reads against a running ckv-meta."""

import argparse
import csv
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--connector", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=["reference", "write", "read"], required=True)
    args = parser.parse_args()
    from cascadekv import _cascadekv as native
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    config = KVTransferConfig(**json.loads(args.connector.read_text()))
    profile = config.kv_connector_extra_config["io_config"]
    ranks, size, _, _, shards = native.profile_geometry(profile)
    if native.BACKEND != "corex" or (ranks, shards) != (2, 2):
        parser.error("expected a COREX TP=2 profile with two distinct KV shards")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    prefix = root / args.phase
    os.environ["CASCADEKV_IO_TRACE"] = str(prefix)
    reference = root / "native.json"
    written = root / "tokens.json"
    native_run = args.phase == "reference"
    reading = args.phase == "read"
    if native_run and reference.exists():
        parser.error("choose a new output directory for the native run")
    if not native_run and not reference.exists():
        parser.error("run the reference phase first")
    if reading and not written.exists():
        parser.error("run the write phase before reading")
    if args.phase == "write" and written.exists():
        parser.error("choose a new output directory")
    if any(root.glob(f"{args.phase}.*.csv")):
        parser.error("this phase already has traces in the output directory")

    def counts(rank):
        with Path(f"{prefix}.{rank}.csv").open() as f:
            rows = list(csv.DictReader(f))
        return {
            k: sum(int(row["bytes"]) for row in rows if row["kind"] == k)
            for k in ("W", "R", "H", "J")
        }

    engine = LLM(
        model=args.model, tensor_parallel_size=2, dtype="bfloat16", block_size=16,
        enforce_eager=True, enable_prefix_caching=True, gpu_memory_utilization=0.77,
        max_model_len=4096, max_num_seqs=4, max_num_batched_tokens=2048,
        disable_custom_all_reduce=True, seed=42, kv_transfer_config=None if native_run else config,
    )
    try:
        params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
        outputs = []
        for length in ((513, 1025) * (2 if native_run else 1)):
            # Different first tokens prevent local prefix hits across requests.
            ids = list(range(length, 2 * length))
            result = engine.generate(
                [{"prompt_token_ids": ids}], params, use_tqdm=False
            )[0]
            tokens = list(result.outputs[0].token_ids)
            print("prompt", length, "cached", result.num_cached_tokens, "output", tokens)
            hit = reading or (native_run and len(outputs) >= 2)
            if result.num_cached_tokens != (length - 1 if hit else 0) or len(tokens) != 8:
                raise RuntimeError("unexpected cached or generated token count")
            outputs.append(tokens)

        # BF16 prefill and one-token decode can rank near-tied logits
        # differently. Compare each pass with the same native execution mode.
        if native_run:
            reference.write_text(json.dumps({"cold": outputs[:2], "hit": outputs[2:]}))
            print("PASS native reference, cold and GPU prefix hit")
            return
        baseline = json.loads(reference.read_text())
        expected = dict(W=0, R=0, H=0, J=0)
        expected["R" if reading else "W"] = 6 * size
        deadline = time.monotonic() + 30
        while True:
            totals = [counts(rank) for rank in range(ranks)]
            if all(total == expected for total in totals):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f"expected {expected} per rank, saw {totals}")
            time.sleep(0.05)
        if reading:
            if json.loads(written.read_text()) != baseline["cold"]:
                raise RuntimeError("write phase differs from native cold prefill")
            if outputs != baseline["hit"]:
                raise RuntimeError("SSD restore differs from native GPU prefix reuse")
            print("Cold vs cached output identical:", outputs == baseline["cold"])
        else:
            if outputs != baseline["cold"]:
                raise RuntimeError("write phase differs from native cold prefill")
            written.write_text(json.dumps(outputs))
        print("PASS", args.phase, totals)
    finally:
        engine.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
