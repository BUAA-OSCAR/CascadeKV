"""Run vLLM or ShareGPT on CascadeKV, LMCache Disk or Mooncake SSD."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from contextlib import ExitStack
from pathlib import Path

import bandwidth
import baselines
import replay
from common import port_open, process, read, validate_tp, wait_for, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXAMPLES = {
    "qwen2.5": ROOT / "examples/qwen2.5-14b",
    "deepseek": ROOT / "examples/deepseek-v2-lite",
}


def select_storage(cfg, spdk=None, *, model="qwen2.5", workload="vllm_benchmark"):
    """Resolve storage without changing the workload or staging budget."""
    io = cfg["io"].copy()
    if spdk is not None:
        required = {"devices", "offset_mib", "shm_id", "allow_raw_nvme", "read_priority"}
        optional = {"chunk_sizing", "pool_name", "store_gib"}
        if not required <= spdk.keys() or spdk.keys() - required - optional:
            raise ValueError("use the device settings in benchmarks/spdk.json")
        for key in ("storage_path", "chunk_sizing", "mla_read_pool_mib"):
            io.pop(key, None)
        io.update(spdk, backend="spdk")
    if io["backend"] not in ("spdk", "io_uring"):
        raise ValueError("expected spdk or io_uring")
    if "create_blobstore" in io or "create_pool" in io:
        raise ValueError("pool creation is never a profile setting")
    resolved = dict(cfg, io=io)
    if io["backend"] == "spdk":
        weights = Path(io["model_config"]).parent if model in EXAMPLES else Path(model)
        name = io.setdefault("pool_name", f"benchmark-{weights.name}-{workload}")
        if (not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,95}", name)
                or name in (".", "..")):
            raise ValueError("set a valid SPDK pool_name in the device profile")
        io["read_qd"] = 4
        resolved.pop("scratch_mount", None)
        resolved.pop("scratch_subdir", None)
    return resolved


def validate_raw(io):
    devices = io.get("devices")
    if (io.get("allow_raw_nvme") is not True or not isinstance(devices, list)
            or not 1 <= len(devices) <= 32 or not all(isinstance(d, str) for d in devices)
            or len(set(devices)) != len(devices)
            or any(not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", d)
                   for d in devices)):
        raise ValueError("verify the dedicated SPDK PCI addresses and allow_raw_nvme")


def meta_command(meta, profile, socket, io):
    if io["backend"] == "spdk":
        validate_raw(io)
        if not io.get("pool_name"):
            raise ValueError("SPDK benchmarks require a named pool")
    return [meta, profile, socket]


def file_scratch(cfg, io=None, *, baseline=False):
    mount = Path(cfg["scratch_mount"]).resolve()
    scratch = (mount / cfg.get("scratch_subdir", ".")).resolve()
    if io is not None:
        if not mount.is_mount() or mount == Path("/"):
            raise RuntimeError(f"expected a dedicated scratch mount at {mount}")
        if (not scratch.is_relative_to(mount) or not scratch.is_dir()
                or scratch.stat().st_dev != mount.stat().st_dev
                or not os.access(scratch, os.W_OK)):
            raise RuntimeError(f"expected writable scratch directory on {mount}: {scratch}")
        need = (1024 << 30) if baseline else io["capacity_gib"] << 30
        need += 4 << 30
        if shutil.disk_usage(mount).free < need:
            raise RuntimeError("insufficient free space for the cache budget")
    return scratch


def configure(cfg, out, pool, socket, model="qwen2.5", system="cascadekv", workload="vllm_benchmark"):
    io = cfg["io"].copy()
    if io["backend"] == "io_uring":
        io["storage_path"] = str(pool)
    elif io["backend"] != "spdk" or "storage_path" in io:
        raise ValueError("invalid storage backend or file path")
    devices = [str(i) for i in cfg["gpus"]] if "gpus" in cfg else [str(cfg["gpu"])]
    tp = io["ranks"]
    if system == "cascadekv":
        validate_tp(tp)
    if (
        not devices
        or len(devices) != tp
        or len(set(devices)) != tp
        or any(not i.isdigit() for i in devices)
        or len(io["cores"]) != tp
        or len(set(io["cores"])) != tp
        or io["snapshot_core"] in io["cores"]
    ):
        raise ValueError("expected one distinct GPU and I/O core per rank")
    gib = io.get("capacity_gib")
    if "capacity" in io or type(gib) is not int or not 0 < gib < 1 << 34:
        raise ValueError("set io.capacity_gib to the storage budget in GiB")
    weights = Path(io["model_config"]).parent if model in EXAMPLES else Path(model)
    if model in EXAMPLES and Path(io["model_config"]).name != "config.json":
        raise ValueError("io.model_config must point to the model config.json")
    env = dict(
        os.environ,
        AE_BANDWIDTH_DIR=str(out),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=",".join(devices),
        VLLM_ALLOW_LONG_MAX_MODEL_LEN="1",
    )
    for key in ("CASCADEKV_IO_TRACE", "LMCACHE_CONFIG_FILE", "MOONCAKE_CONFIG_PATH",
                "MOONCAKE_URING_READ_METRICS", "MOONCAKE_OFFLOAD_LOCAL_STAGING",
                "MOONCAKE_OFFLOAD_LOCAL_HOST_COPY"):
        env.pop(key, None)
    connector = dict(
        kv_connector="CascadeKVConnector",
        kv_connector_module_path="cascadekv.connector",
        kv_role="kv_both",
        kv_connector_extra_config=dict(
            io_config=str(out / "io.json"),
            metadata_socket=str(socket),
            cache_namespace=f"benchmark-{weights.name}-{workload}",
            async_restore=True,
        ),
    )
    if "model" in cfg["engine"]:
        raise ValueError("set the weights path with io.model_config or --model")
    if "kv_transfer_config" in cfg["engine"]:
        raise ValueError("the benchmark manages kv_transfer_config")
    if "staging_gib" in cfg:
        raise ValueError("Set io.staging_gib to the instance budget in GiB")
    if system != "cascadekv":
        connector = dict(kv_connector="LMCacheConnectorV1", kv_role="kv_both")
    engine = dict(
        dtype="bfloat16",
        tensor_parallel_size=tp,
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
    engine["model"] = str(weights.resolve())
    if engine["async_scheduling"] is not False or engine["enable_prefix_caching"] is not True:
        raise ValueError("use synchronous scheduling and enable prefix caching for comparisons")
    if engine["dtype"] != "bfloat16":
        raise ValueError("These examples require BF16")
    if engine["tensor_parallel_size"] != tp or engine["cpu_offload_gb"] != 0:
        raise ValueError("expected matching TP and no parameter offload")
    if workload == "vllm_benchmark" and not 0 < cfg["prompt_tokens"] <= engine["max_model_len"] - 16:
        raise ValueError("leave room for 16 generated tokens")
    io["model_config"] = str((Path(engine["model"]) / "config.json").resolve())
    return io, engine, env


def cpu_binding(cfg):
    node = str(cfg["numa_node"])
    cpu_root = Path(f"/sys/devices/system/node/node{node}")
    cpus = {int(p.name[3:]) for p in cpu_root.glob("cpu[0-9]*")} & os.sched_getaffinity(
        0
    )
    reserved = {*cfg["io"]["cores"], cfg["io"]["snapshot_core"]}
    if not reserved < cpus:
        raise ValueError("Check numa_node, cores and snapshot_core")
    return node, ",".join(map(str, sorted(cpus - reserved)))


def server(options, port):
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        "ae",
        "--default-chat-template-kwargs",
        '{"enable_thinking":false}',
    ]
    for name, value in options.items():
        flag = name.replace("_", "-")
        if isinstance(value, bool):
            command.append(("--" if value else "--no-") + flag)
        else:
            command.extend(
                [
                    "--" + flag,
                    json.dumps(value) if isinstance(value, dict) else str(value),
                ]
            )
    return command


def measure(root, cfg, config, env, binding, args):
    node, mask = binding
    prefix = ["numactl", f"--physcpubind={mask}", f"--membind={node}"]
    if args.workload == "vllm_benchmark":
        command = prefix + [sys.executable, str(HERE / "replay.py"), str(root),
                            str(cfg["prompt_tokens"])]
        with (root / "engine.log").open("w") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        return read(root / "offline.json")
    port = args.port
    if port_open(port):
        raise RuntimeError(f"port {port} in use")
    url = f"http://127.0.0.1:{port}"

    def healthy():
        try:
            with urllib.request.urlopen(url + "/health", timeout=3) as resp:
                return resp.status == 200
        except OSError:
            return False

    log = root / "server.log"
    with process(prefix + server(config, port), log, env) as proc:
        wait_for(proc, healthy, 1200)
        bandwidth.check_mooncake(env)
        endpoint = url + "/v1/chat/completions"
        prompts = replay.sharegpt(
            endpoint,
            config["model"],
            args.sharegpt, args.history, root, config["trust_remote_code"],
        )
    return replay.online_rows(log, prompts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen2.5", help="example alias or local model directory")
    parser.add_argument(
        "--config", type=Path, help="override the model's benchmark.json"
    )
    parser.add_argument("--output", type=Path, help="new results directory")
    parser.add_argument(
        "--dry-run", action="store_true", help="print resolved settings only"
    )
    parser.add_argument("--spdk-profile", type=Path, help="SPDK device and named pool settings")
    parser.add_argument("--create-pool", action="store_true",
                        help="create a new named pool in an already formatted SPDK store")
    parser.add_argument("--system", choices=("cascadekv", "lmcache", "mooncake"),
                        default="cascadekv")
    parser.add_argument("--workload", choices=("vllm_benchmark", "sharegpt"),
                        default="vllm_benchmark")
    parser.add_argument("--sharegpt", type=Path, default=os.getenv("SHAREGPT"),
                        help="original ShareGPT JSON file")
    parser.add_argument("--history", type=Path, help="shared ShareGPT reply directory")
    parser.add_argument("--port", type=int, default=18019, help="local vLLM port for ShareGPT")
    args = parser.parse_args()
    if args.model not in EXAMPLES:
        if not args.config:
            parser.error("pass --config with a local model directory")
        args.model = str(Path(args.model).resolve())
    native = args.system == "cascadekv"
    if not native and (args.spdk_profile or args.create_pool):
        parser.error("SPDK options apply only to CascadeKV")
    cfg = select_storage(read(args.config or EXAMPLES[args.model] / "benchmark.json"),
                         read(args.spdk_profile) if args.spdk_profile else None,
                         model=args.model, workload=args.workload)
    raw = cfg["io"]["backend"] == "spdk"
    if raw and not native:
        parser.error("use the mounted SSD template for LMCache and Mooncake")
    if args.create_pool and not raw:
        parser.error("--create-pool requires SPDK")
    parent = ROOT / "build/benchmarks" / Path(args.model).name / args.workload
    if args.workload == "sharegpt":
        args.history = (args.history or parent / "history").resolve()
        if not args.dry_run and not (args.sharegpt and args.sharegpt.is_file()):
            parser.error("pass --sharegpt FILE or set SHAREGPT")
    backend = cfg["io"]["backend"] if native else (
        "disk" if args.system == "lmcache" else "mooncake_store"
    )
    parent = parent / f"{args.system}-{backend}-tp{cfg['io']['ranks']}"
    scratch = None if raw else file_scratch(cfg)
    prefix = os.environ.get("CKV_PREFIX")
    meta = (Path(prefix).resolve() / "bin/ckv-meta" if prefix
            else Path(shutil.which("ckv-meta") or "ckv-meta"))
    io, engine, resolved = configure(
        cfg, (args.output or parent).resolve(), None if raw else scratch / "<temporary-pool>",
        Path("/tmp/<socket>/meta.sock"), args.model, args.system, args.workload,
    )
    run = dict(system=args.system, backend=backend, workload=args.workload,
               model=args.model, ranks=io["ranks"], gpus=resolved["CUDA_VISIBLE_DEVICES"],
               numa_node=cfg["numa_node"])
    if native:
        extra = engine["kv_transfer_config"]["kv_connector_extra_config"]
        run.update(async_restore=extra["async_restore"], read_qd=io.get("read_qd", 32))
    if raw:
        run.update(pool_name=io["pool_name"], create_pool=args.create_pool)
    if args.workload == "vllm_benchmark":
        run.update(prompt_tokens=cfg["prompt_tokens"])
    else:
        run.update(history=str(args.history), source=str(args.sharegpt) if args.sharegpt else None,
                   fill_sessions=4096, replay_sessions=64, port=args.port)
    if args.dry_run:
        preview = dict(run, engine=engine)
        if native:
            preview.update(io=io, executable=str(meta))
        else:
            profile, env = baselines.profile(args.system, scratch / "<temporary-pool>", io["ranks"])
            preview.update(lmcache=profile, offload=env)
        print(json.dumps(preview, indent=2))
        return

    if not Path(io["model_config"]).is_file():
        raise RuntimeError("check io.model_config and the model directory")
    if native and not meta.is_file():
        raise RuntimeError("check ckv-meta and CKV_PREFIX")
    if raw:
        validate_raw(io)
    else:
        scratch = file_scratch(cfg, io, baseline=not native)
    if not shutil.which("numactl"):
        raise RuntimeError("numactl is required")
    binding = cpu_binding(cfg)
    busy = subprocess.check_output([
        "nvidia-smi", "-i", run["gpus"], "--query-compute-apps=pid", "--format=csv,noheader",
    ])
    if busy.strip():
        raise RuntimeError("selected GPU is already in use")
    if args.workload == "sharegpt":
        replay.check_source(args.sharegpt)
        if port_open(args.port):
            raise RuntimeError(f"port {args.port} in use")
    if args.output:
        out = args.output.resolve()
        out.mkdir(parents=True, exist_ok=False)
    else:
        parent.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(dir=parent, prefix="run-"))
    print("Results", out, flush=True)
    (out / "cache").mkdir()
    write(out / "benchmark.json", cfg)
    write(out / "run.json", run)
    with ExitStack() as stack:
        pool = None if raw else Path(stack.enter_context(
            tempfile.TemporaryDirectory(dir=scratch, prefix="ckv-benchmark-")))
        tmp = stack.enter_context(tempfile.TemporaryDirectory(dir="/tmp", prefix="ckv-"))
        socket = Path(tmp) / "meta.sock"
        io, engine, env = configure(cfg, out, pool, socket, args.model, args.system, args.workload)
        env.update(HOME=str(out), TMPDIR=tmp, XDG_CACHE_HOME=str(out / "cache"))
        write(out / "engine.json", engine)
        if native:
            write(out / "io.json", io)
            command = meta_command(meta, out / "io.json", socket, io)
            if args.create_pool:
                subprocess.run([meta.with_name("ckv-pool"), "create", "--config", out / "io.json"],
                               env=env, check=True)
            child = stack.enter_context(process(
                command,
                out / "meta.log", env, shutdown_timeout=120
            ))
            wait_for(child, socket.is_socket, 600)
        else:
            profile, offload = baselines.profile(args.system, pool, io["ranks"])
            write(out / "lmcache.yaml", profile)
            env.update(offload, LMCACHE_CONFIG_FILE=str(out / "lmcache.yaml"),
                       LMCACHE_USE_EXPERIMENTAL="True", LMCACHE_TRACK_USAGE="false")
            if args.system == "mooncake":
                write(out / "offload.json", offload)
                baselines.start_mooncake(stack, out, env)
        rows = measure(out, cfg, engine, env, binding, args)
    if native and child.returncode:
        raise RuntimeError("metadata shutdown failed, see meta.log")
    write(out / "requests.json", rows)
    summary = replay.summarize(rows, args.workload, read(out / "timing.json"))
    summary.update(run)
    write(out / "summary.json", summary)
    results = bandwidth.measure(
        out, args.system, args.workload, io["ranks"],
        tpot_ms={phase: s["tpot_ms"] for phase, s in summary["phases"].items()},
    )
    for result in results:
        result["backend"] = backend
    write(out / "bandwidth.json", results)
    print(json.dumps(dict(summary=summary, bandwidth=results), indent=2))


if __name__ == "__main__":
    main()
