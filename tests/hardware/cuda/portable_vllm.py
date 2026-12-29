# SPDX-License-Identifier: Apache-2.0
"""Opt-in restart check. Use an idle GPU and a private SSD directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def generate():
    from vllm import LLM, SamplingParams
    model, tp, connector, output, blocks = sys.argv[2:]
    prefix = int(blocks) * 256
    llm = LLM(model=model, tensor_parallel_size=int(tp), dtype="bfloat16",
              enforce_eager=True, gpu_memory_utilization=0.93,
              max_num_seqs=4, max_model_len=max(4096, prefix + 256), block_size=16,
              max_num_batched_tokens=2048, enable_prefix_caching=True,
              async_scheduling=False, kv_transfer_config=json.loads(connector))
    prompt = [100 + (i * 29) % 7000 for i in range(prefix + 1)]
    result = llm.generate([dict(prompt_token_ids=prompt)],
                          SamplingParams(temperature=0, max_tokens=4, logprobs=5),
                          use_tqdm=False)[0]
    seq = result.outputs[0]
    data = dict(ids=list(seq.token_ids), cached=getattr(result, "num_cached_tokens", None),
                logprobs={str(k): v.logprob for k, v in seq.logprobs[0].items()})
    Path(output).write_text(json.dumps(data))
    print("GENERATION", data, flush=True)
    time.sleep(3 if prefix > 4096 else 1)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--pool-parent", required=True, type=Path)
    parser.add_argument("--tp", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--cores", type=int, nargs="+", required=True)
    parser.add_argument("--prefix-blocks", type=int, default=2,
                        help="256-token blocks to restore (128 exercises a 32K prefix)")
    args = parser.parse_args()
    if not 1 <= args.prefix_blocks <= 1024:
        parser.error("prefix-blocks must be between 1 and 1024")
    if len(args.cores) < max(args.tp) + 1:
        parser.error("supply one core per rank plus one snapshot core")
    model_config = (Path(args.model) / "config.json").resolve()
    from cascadekv import _cascadekv as native
    meta = Path(os.environ["CKV_PREFIX"]) / "bin/ckv-meta"
    # An SSD may be mounted noexec. Keep JIT libraries and sockets off it.
    with (tempfile.TemporaryDirectory(prefix="ckv-ipc-") as tmp,
          tempfile.TemporaryDirectory(prefix="ckv-reopen-", dir=args.pool_parent) as disk):
        root = Path(tmp)
        profile = root / "io.json"
        first = None
        for i, tp in enumerate(args.tp):
            sock = root / f"s{i}"
            io = dict(backend="io_uring", model_config=str(model_config),
                      storage_path=str(Path(disk).resolve() / "pool"),
                      capacity=max(8, 2 * args.prefix_blocks), ranks=tp,
                      staging_gib=1,
                      cores=args.cores[:tp], snapshot_core=args.cores[-1],
                      read_priority=True,
                      snapshot_interval_ms=300)
            if i:
                measurements = dict(ssd_gib_s=8, h2d_gib_s=16,
                    control_us=0.25, dseq_kib=128, ssd_count=2, stripe_kib=128)
                (root / "calibration.json").write_text(json.dumps(measurements))
            profile.write_text(json.dumps(io))
            layout, _ = native.profile_info(str(profile))
            _, block_bytes, _, _, writers = native.profile_geometry(str(profile))
            extra = dict(
                io_config=str(profile),
                metadata_socket=str(sock),
                cache_namespace=layout,
                async_restore=True,
            )
            connector = dict(kv_connector="CascadeKVConnector",
                             kv_connector_module_path="cascadekv.connector",
                             kv_role="kv_both", kv_connector_extra_config=extra)
            output = root / f"result{i}.json"
            trace = root / f"io{i}"
            owner = subprocess.Popen([meta, profile, sock])
            try:
                for _ in range(500):
                    if sock.exists() or owner.poll() is not None:
                        break
                    time.sleep(0.01)
                assert sock.exists()
                subprocess.run([sys.executable, __file__, "--generate", args.model,
                                str(tp), json.dumps(connector), output, str(args.prefix_blocks)],
                               env=dict(os.environ, TMPDIR=str(root), CASCADEKV_IO_TRACE=str(trace)),
                               check=True)
            finally:
                owner.terminate()
                assert owner.wait(timeout=15) == 0
            data = json.loads(output.read_text())
            total_read = 0
            for rank in range(tp):
                rows = Path(f"{trace}.{rank}.csv").read_text().splitlines()
                read = sum(int(row.split(",")[1]) for row in rows if row.startswith("R,"))
                print("RESTART", layout, i, tp, rank, read, data, flush=True)
                total_read += read
                if layout == "mla" and i:
                    joined = sum(int(r.split(",")[1]) for r in rows if r.startswith("J,"))
                    gpu = sum(int(r.split(",")[1]) for r in rows if r.startswith("G,"))
                    print("MLA_RESTORE", rank, "read", read, "joined", joined, "gpu", gpu, flush=True)
                    assert read + joined == gpu == args.prefix_blocks * block_bytes
            assert total_read == (args.prefix_blocks * block_bytes * writers if i else 0)
            if data["cached"] is not None:
                assert data["cached"] == (args.prefix_blocks * 256 if i else 0)
            if first is None:
                first = data
            else:
                assert first["ids"] == data["ids"], (first, data)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--generate"]:
        generate()
    else:
        run()
