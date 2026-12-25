"""Single-GPU Figure 8 vLLM replay using a private, disposable file pool."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "AE"))
import bandwidth
import prefill
from common import process, read, wait_for, write


def configure(cfg, out, pool, socket):
    io = dict(cfg["io"], storage_path=str(pool))
    if io["backend"] != "io_uring" or io["ranks"] != 1 or len(io["cores"]) != 1:
        raise ValueError("expected one io_uring rank and one I/O core")
    env = dict(os.environ, MODEL_ROOT=cfg["model_root"],
               AE_NUMA_NODE=str(cfg["numa_node"]), AE_IO_MASK=hex(1 << io["cores"][0]),
               AE_SNAPSHOT_CORE=str(io["snapshot_core"]), AE_BANDWIDTH_DIR=str(out),
               AE_VLLM_PROMPT_TOKENS=str(cfg["prompt_tokens"]),
               CUDA_VISIBLE_DEVICES=str(cfg["gpu"]), VLLM_ALLOW_LONG_MAX_MODEL_LEN="1")
    env.pop("CASCADEKV_IO_TRACE", None)
    connector = read(HERE / "connector.json")
    connector["kv_connector_extra_config"].update(
        io_config=str(out / "io.json"), metadata_socket=str(socket),
        capacity=io["capacity"], staging_gib=cfg["staging_gib"],
        cache_namespace="ae-qwen2.5", stage="full", async_restore=True)
    engine = prefill.options("qwen2.5", "cascadekv", connector, env)
    engine.update(cfg["engine"])
    if engine["tensor_parallel_size"] != 1 or engine["cpu_offload_gb"] != 0:
        raise ValueError("expected TP=1 and no parameter offload")
    if not 0 < cfg["prompt_tokens"] <= engine["max_model_len"] - 16:
        raise ValueError("leave room for 16 generated tokens")
    return io, engine, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "benchmark.json")
    parser.add_argument("--output", type=Path, help="new results directory")
    parser.add_argument("--dry-run", action="store_true", help="print resolved settings only")
    args = parser.parse_args()
    cfg = read(args.config)
    mount = Path(cfg["scratch_mount"]).resolve()
    meta = Path(os.environ["CKV_PREFIX"]).resolve() / "bin/ckv-meta"
    parent = ROOT / "build/fig8-qwen-tp1"
    if args.dry_run:
        io, engine, _ = configure(cfg, (args.output or parent).resolve(),
                                  mount / "<temporary-pool>", Path("/tmp/<socket>/meta.sock"))
        print(json.dumps(dict(io=io, engine=engine, prompt_tokens=cfg["prompt_tokens"],
                              executable=str(meta)), indent=2))
        return
    if not mount.is_mount() or mount == Path("/"):
        raise RuntimeError(f"expected a dedicated scratch mount at {mount}")
    need = cfg["io"]["capacity"] * cfg["io"]["block_bytes"] + (4 << 30)
    if shutil.disk_usage(mount).free < need:
        raise RuntimeError("insufficient free space for the preallocated pool")
    if not meta.is_file() or not (Path(cfg["model_root"]) / "Qwen2.5-14B/config.json").is_file():
        raise RuntimeError("check CKV_PREFIX and model_root")
    busy = subprocess.check_output(["nvidia-smi", "-i", str(cfg["gpu"]),
                                    "--query-compute-apps=pid", "--format=csv,noheader"])
    if busy.strip():
        raise RuntimeError("selected GPU is already in use")
    if args.output:
        out = args.output.resolve()
        out.mkdir(parents=True, exist_ok=False)
    else:
        parent.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(dir=parent, prefix="run-"))
    print("Results", out)
    for kind in ("tmp", "cache"):
        (out / kind).mkdir()
    write(out / "benchmark.json", cfg)
    with tempfile.TemporaryDirectory(dir=mount, prefix="ckv-fig8-") as pool, \
            tempfile.TemporaryDirectory(dir="/tmp", prefix="ckv-") as tmp:
        socket = Path(tmp) / "meta.sock"
        io, engine, env = configure(cfg, out, pool, socket)
        env.update(HOME=str(out), TMPDIR=str(out / "tmp"),
                   XDG_CACHE_HOME=str(out / "cache"))
        write(out / "io.json", io)
        write(out / "engine.json", engine)
        with process([meta, out / "io.json", socket], out / "meta.log",
                     env, shutdown_timeout=120) as child:
            wait_for(child, socket.is_socket, 600)
            rows = prefill.measure(out, out / "history", "vllm", engine, env)
        if child.returncode:
            raise RuntimeError("metadata shutdown failed, see meta.log")
    write(out / "requests.json", rows)
    summary = prefill.summarize(rows, "vllm")
    write(out / "summary.json", summary)
    result, = bandwidth.measure(out, "cascadekv", "vllm")
    if not result["read_bytes"]:
        raise RuntimeError("no SSD read samples, check engine.log")
    print(json.dumps(dict(summary=summary, bandwidth=result), indent=2))


if __name__ == "__main__":
    main()
