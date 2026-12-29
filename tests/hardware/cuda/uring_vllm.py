# SPDX-License-Identifier: Apache-2.0
"""Offline TP=1 smoke test. Run with the io_uring Python package on PYTHONPATH."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

PREFIX_BLOCKS = 2


def pool_capacity(slots):
    # Slots::target reserves at most 1/8 of the pool for recycling. The
    # remaining 7/8 must hold the prefix and one replacement per staging slot.
    required = PREFIX_BLOCKS + slots
    return (8 * required + 6) // 7  # ceil(required * 8 / 7)


def infer(model, connector):
    from cascadekv import _cascadekv as native
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    config = json.loads(connector.read_text())
    profile = config["kv_connector_extra_config"]["io_config"]
    _, _, capacity, slots, _ = native.profile_geometry(profile)
    if capacity - capacity // 8 < slots + PREFIX_BLOCKS:
        raise RuntimeError("pool too small to retain the prefix during staging eviction")
    prefix_tokens = PREFIX_BLOCKS * native.BLOCK_TOKENS
    engine = LLM(
        model=model, tensor_parallel_size=1, dtype="bfloat16",
        max_model_len=4096, gpu_memory_utilization=0.865, block_size=16,
        max_num_seqs=4, enable_prefix_caching=True, async_scheduling=False,
        enforce_eager=True, disable_log_stats=False,
        kv_transfer_config=KVTransferConfig(**config),
    )

    def generate(token, count):
        request = {"prompt_token_ids": [token] * count + [43]}
        return engine.generate(
            [request], SamplingParams(temperature=0, max_tokens=1), use_tqdm=False
        )[0]

    first = generate(42, prefix_tokens)
    # Evict both staging hits without evicting the original SSD keys.
    for k in range(0, slots, 7):
        generate(500 + k, min(7, slots - k) * native.BLOCK_TOKENS)
        time.sleep(0.5)
    time.sleep(2)
    if not engine.reset_prefix_cache(reset_connector=False):
        raise RuntimeError("could not clear the engine prefix cache")
    second = generate(42, prefix_tokens)
    print("cached tokens", first.num_cached_tokens, second.num_cached_tokens,
          "generated", first.outputs[0].token_ids, second.outputs[0].token_ids, flush=True)
    if (first.num_cached_tokens or second.num_cached_tokens != prefix_tokens or
            first.outputs[0].token_ids != second.outputs[0].token_ids):
        raise RuntimeError("unexpected cache hit or output mismatch")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("meta", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--infer", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.infer:
        infer(str(args.model.resolve()), args.infer)
        return
    sample = Path(__file__).resolve().parents[3] / "examples/qwen2.5-14b"
    with tempfile.TemporaryDirectory(prefix="ckv-smoke-", dir=args.scratch) as temp:
        root = Path(temp).resolve()
        sock, profile, connector = root / "meta.sock", root / "io.json", root / "connector.json"
        cfg = json.loads((sample / "benchmark.json").read_text())["io"]
        # Probe with the native staging cap so the pool size cannot limit slots.
        cfg.pop("capacity_gib", None)
        cfg.update(capacity=128, staging_gib=1)
        cfg["storage_path"] = str(root / "pool")
        cfg["model_config"] = str(args.model.resolve() / "config.json")
        from cascadekv import _cascadekv as native
        profile.write_text(json.dumps(cfg))
        _, block_bytes, _, slots, _ = native.profile_geometry(str(profile))
        cfg["capacity"] = pool_capacity(slots)
        print("staging slots", slots, "pool blocks", cfg["capacity"], flush=True)
        profile.write_text(json.dumps(cfg))
        opts = json.loads((sample / "connector.json").read_text())
        opts["kv_connector_extra_config"].update(io_config=str(profile), metadata_socket=str(sock))
        connector.write_text(json.dumps(opts))
        proc = subprocess.Popen([args.meta.resolve(), profile, sock])
        try:
            for _ in range(500):
                if sock.exists() or proc.poll() is not None:
                    break
                time.sleep(0.01)
            if not sock.exists():
                raise RuntimeError("metadata startup failed")
            env = dict(os.environ, CASCADEKV_IO_TRACE=str(root / "io"), PYTHONHASHSEED="0",
                       HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1")
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--infer", connector],
                           env=env, check=True)
        finally:
            proc.terminate()
            if proc.wait(timeout=20):
                raise RuntimeError("metadata shutdown failed")
        with (root / "io.0.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        reads = [int(r["bytes"]) for r in rows if r["kind"] == "R"]
        writes = [int(r["bytes"]) for r in rows if r["kind"] == "W"]
        print("trace reads", len(reads), sum(reads), "writes", len(writes), sum(writes))
        if sum(reads) != PREFIX_BLOCKS * block_bytes or not writes:
            raise RuntimeError("expected exactly two KV blocks read from storage")
        print("PASS TP=1 io_uring external KV restore")


if __name__ == "__main__":
    main()
