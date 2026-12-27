"""vLLM replay using a private, disposable file pool."""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from replay import bandwidth, read, summarize, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXAMPLES = {
    "qwen2.5": HERE,
    "deepseek": HERE.parent / "deepseek-v2-lite-uring",
}


def configure(cfg, out, pool, socket, model="qwen2.5"):
    io = dict(cfg["io"], storage_path=str(pool))
    devices = [str(i) for i in cfg["gpus"]] if "gpus" in cfg else [str(cfg["gpu"])]
    tp = io["ranks"]
    if (
        io["backend"] != "io_uring"
        or tp not in (1, 2)
        or len(devices) != tp
        or len(set(devices)) != tp
        or any(not i.isdigit() for i in devices)
        or len(io["cores"]) != tp
        or len(set(io["cores"])) != tp
        or io["snapshot_core"] in io["cores"]
    ):
        raise ValueError("expected one distinct GPU and I/O core per rank")
    # Qwen shards its cache across ranks. MLA stores the full latent per rank.
    if model == "qwen2.5":
        name, expected = "Qwen2.5-14B", (48 << 20) // tp
    else:
        name, expected = "deepseek-V2-Lite-16b", 7776 << 10
    if io["block_bytes"] != expected:
        raise ValueError(f"{name} BF16 needs {expected} bytes per rank per 256 tokens")
    env = dict(
        os.environ,
        AE_BANDWIDTH_DIR=str(out),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=",".join(devices),
        VLLM_ALLOW_LONG_MAX_MODEL_LEN="1",
    )
    env.pop("CASCADEKV_IO_TRACE", None)
    connector = read(EXAMPLES[model] / "connector.json")
    if "staging_gib" in cfg:
        if "staging_gib" in io:
            raise ValueError("Set io.staging_gib for the instance or staging_gib per rank, not both")
        connector["kv_connector_extra_config"]["staging_gib"] = cfg["staging_gib"]
    elif "staging_gib" not in io:
        raise ValueError("Set io.staging_gib to the instance budget in GiB")
    connector["kv_connector_extra_config"].update(
        io_config=str(out / "io.json"),
        metadata_socket=str(socket),
        capacity=io["capacity"],
        cache_namespace=f"ae-{model}",
    )
    engine = dict(
        model=str(Path(cfg["model_root"]).resolve() / name),
        dtype="bfloat16",
        tensor_parallel_size=2,
        enforce_eager=True,
        trust_remote_code=True,
        gpu_memory_utilization=0.90,
        max_num_seqs=64,
        max_model_len=100256,
        enable_prefix_caching=True,
        async_scheduling=False,
        hf_overrides={},
        kv_transfer_config=connector,
    )
    engine.update(cfg["engine"])
    if engine["dtype"] != "bfloat16":
        raise ValueError("These examples require BF16")
    if engine["tensor_parallel_size"] != tp or engine["cpu_offload_gb"] != 0:
        raise ValueError("expected matching TP and no parameter offload")
    if not 0 < cfg["prompt_tokens"] <= engine["max_model_len"] - 16:
        raise ValueError("leave room for 16 generated tokens")
    io["model_config"] = str((Path(engine["model"]) / "config.json").resolve())
    return io, engine, env


@contextmanager
def process(command, logfile, env, shutdown_timeout=30):
    with logfile.open("w") as log:
        child = subprocess.Popen(
            command,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            yield child
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(shutdown_timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()


def wait_for(server, healthy, timeout):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if server.poll() is not None:
            raise RuntimeError(
                f"service exited on startup, check its log ({server.args[0]})"
            )
        if healthy():
            return
        time.sleep(1)
    raise TimeoutError(f"service did not become ready ({server.args[0]})")


def measure(out, cfg, env):
    node = str(cfg["numa_node"])
    cpu_root = Path(f"/sys/devices/system/node/node{node}")
    cpus = {int(p.name[3:]) for p in cpu_root.glob("cpu[0-9]*")} & os.sched_getaffinity(
        0
    )
    reserved = {*cfg["io"]["cores"], cfg["io"]["snapshot_core"]}
    if not reserved < cpus:
        raise ValueError("Check numa_node, cores and snapshot_core")
    binding = ",".join(map(str, sorted(cpus - reserved)))
    cmd = [
        "numactl",
        f"--physcpubind={binding}",
        f"--membind={node}",
        sys.executable,
        str(HERE / "replay.py"),
        str(out),
        str(cfg["prompt_tokens"]),
    ]
    with (out / "engine.log").open("w") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return read(out / "offline.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=EXAMPLES, default="qwen2.5")
    parser.add_argument(
        "--config", type=Path, help="override the model's benchmark.json"
    )
    parser.add_argument("--output", type=Path, help="new results directory")
    parser.add_argument(
        "--dry-run", action="store_true", help="print resolved settings only"
    )
    args = parser.parse_args()
    cfg = read(args.config or EXAMPLES[args.model] / "benchmark.json")
    mount = Path(cfg["scratch_mount"]).resolve()
    meta = Path(os.environ["CKV_PREFIX"]).resolve() / "bin/ckv-meta"
    tag = "qwen" if args.model == "qwen2.5" else args.model
    parent = ROOT / "build" / f"fig8-{tag}-tp{cfg['io']['ranks']}"
    scratch = (mount / cfg.get("scratch_subdir", ".")).resolve()
    if args.dry_run:
        io, engine, _ = configure(
            cfg,
            (args.output or parent).resolve(),
            scratch / "<temporary-pool>",
            Path("/tmp/<socket>/meta.sock"),
            args.model,
        )
        print(
            json.dumps(
                dict(
                    io=io,
                    engine=engine,
                    prompt_tokens=cfg["prompt_tokens"],
                    executable=str(meta),
                ),
                indent=2,
            )
        )
        return
    if not mount.is_mount() or mount == Path("/"):
        raise RuntimeError(f"expected a dedicated scratch mount at {mount}")
    if (
        not scratch.is_relative_to(mount)
        or not scratch.is_dir()
        or scratch.stat().st_dev != mount.stat().st_dev
        or not os.access(scratch, os.W_OK)
    ):
        raise RuntimeError(f"expected writable scratch directory on {mount}: {scratch}")
    io, engine, resolved = configure(
        cfg, parent, scratch, Path("/tmp/meta.sock"), args.model
    )
    if not meta.is_file() or not Path(io["model_config"]).is_file():
        raise RuntimeError("check CKV_PREFIX and model_root")
    model_cfg = read(Path(io["model_config"]))
    text_cfg = model_cfg.get("text_config", model_cfg)
    copies = 1 if text_cfg.get("kv_lora_rank") else io["ranks"]
    need = io["capacity"] * io["block_bytes"] * copies + (4 << 30)
    if shutil.disk_usage(mount).free < need:
        raise RuntimeError("insufficient free space for the preallocated pool")
    busy = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            resolved["CUDA_VISIBLE_DEVICES"],
            "--query-compute-apps=pid",
            "--format=csv,noheader",
        ]
    )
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
    with (
        tempfile.TemporaryDirectory(dir=scratch, prefix="ckv-fig8-") as pool,
        tempfile.TemporaryDirectory(dir="/tmp", prefix="ckv-") as tmp,
    ):
        socket = Path(tmp) / "meta.sock"
        io, engine, env = configure(cfg, out, pool, socket, args.model)
        env.update(
            HOME=str(out), TMPDIR=str(out / "tmp"), XDG_CACHE_HOME=str(out / "cache")
        )
        write(out / "io.json", io)
        write(out / "engine.json", engine)
        with process(
            [meta, out / "io.json", socket], out / "meta.log", env, shutdown_timeout=120
        ) as child:
            wait_for(child, socket.is_socket, 600)
            rows = measure(out, cfg, env)
        if child.returncode:
            raise RuntimeError("metadata shutdown failed, see meta.log")
    write(out / "requests.json", rows)
    summary = summarize(rows)
    write(out / "summary.json", summary)
    result = bandwidth(out, io["ranks"], summary["tpot_ms"])
    write(out / "bandwidth.json", [result])
    print(json.dumps(dict(summary=summary, bandwidth=result), indent=2))


if __name__ == "__main__":
    main()
