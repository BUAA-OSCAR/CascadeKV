# SPDX-License-Identifier: Apache-2.0
"""Run vLLM or ShareGPT on CascadeKV, LMCache Disk or Mooncake SSD."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.common import ROOT, bandwidth, baselines, calibration_files, read, write
from benchmarks.common.accelerator import check_devices
from benchmarks.common.config import (
    EXAMPLES,
    configure,
    cpu_binding,
    file_scratch,
    meta_command,
    select_storage,
    validate_raw,
)
from benchmarks.common.metrics import summarize
from benchmarks.common.processes import metadata_ready, process, wait_for


def initial_cache(root, run):
    """Count blocks recovered on the first join, before any benchmark writes."""
    if run["system"] != "cascadekv":
        # Both baselines start new services with private temporary storage.
        return dict(initial_cache_state="cold")
    log = (root / "meta.log").read_text(errors="replace")
    counts = re.findall(r"^CascadeKV recovered (\d+) committed blocks in \d+ us$", log, re.M)
    if len(counts) != 1:
        raise RuntimeError(f"expected one recovery record in {root / 'meta.log'}")
    count = int(counts[0])
    if count and (run["backend"] == "io_uring" or run.get("create_pool")):
        raise RuntimeError("new cache unexpectedly recovered committed blocks")
    return dict(initial_cache_state="populated" if count else "cold",
                initial_committed_blocks=count)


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
    parser.add_argument("--rocm", action="store_true", help="Use ROCm PyTorch and HIP devices")
    args = parser.parse_args()
    if args.model not in EXAMPLES:
        if not args.config:
            parser.error("pass --config with a local model directory")
        args.model = str(Path(args.model).resolve())
    native = args.system == "cascadekv"
    if args.rocm and not native:
        parser.error("--rocm requires --system cascadekv")
    if not native and (args.spdk_profile or args.create_pool):
        parser.error("SPDK options apply only to CascadeKV")
    config = args.config or EXAMPLES[args.model] / "benchmark.json"
    calibration = calibration_files(args.spdk_profile or config) if native else {}
    cfg = select_storage(read(config),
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
    if args.rocm:
        parent = parent / "hip"
    parent = parent / f"{args.system}-{backend}-tp{cfg['io']['ranks']}"
    scratch = None if raw else file_scratch(cfg)
    prefix = os.environ.get("CKV_PREFIX")
    meta = (Path(prefix).resolve() / "bin/ckv-meta" if prefix
            else Path(shutil.which("ckv-meta") or "ckv-meta"))
    io, engine, resolved = configure(
        cfg, (args.output or parent).resolve(), None if raw else scratch / "<temporary-pool>",
        Path("/tmp/<socket>/meta.sock"), args.model, args.system, args.workload, rocm=args.rocm,
    )
    run = dict(system=args.system, backend=backend, workload=args.workload,
               model=args.model, ranks=io["ranks"], accelerator="hip" if args.rocm else "cuda",
               gpus=resolved["ROCR_VISIBLE_DEVICES" if args.rocm else "CUDA_VISIBLE_DEVICES"],
               numa_node=cfg["numa_node"], capacity_gib=io["capacity_gib"])
    if native:
        extra = engine["kv_transfer_config"]["kv_connector_extra_config"]
        run.update(async_restore=extra["async_restore"], read_qd=io.get("read_qd", 32),
                   chunk_source="calibration.json" if calibration else "default")
    if raw:
        run.update(pool_name=io["pool_name"], create_pool=args.create_pool)
    if args.workload == "vllm_benchmark":
        run.update(prompt_tokens=cfg["prompt_tokens"])
    else:
        from benchmarks.sharegpt import dataset, runner as sharegpt

        run.update(history=str(args.history), source=str(args.sharegpt) if args.sharegpt else None,
                   fill_sessions=dataset.FILL_SESSIONS, replay_sessions=dataset.REPLAY_SESSIONS,
                   port=args.port)
    if args.dry_run:
        preview = dict(run, engine=engine)
        if native:
            preview.update(io=io, executable=str(meta), **calibration)
        else:
            profile, env = baselines.profile(args.system, scratch / "<temporary-pool>", io)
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
        scratch = file_scratch(cfg, io)
    if not shutil.which("numactl"):
        raise RuntimeError("numactl is required")
    binding = cpu_binding(cfg)
    run["gpu_models"] = check_devices(resolved, run["gpus"], args.rocm)
    if args.workload == "sharegpt":
        sharegpt.validate(args.sharegpt, args.port)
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
        io, engine, env = configure(cfg, out, pool, socket, args.model, args.system, args.workload, rocm=args.rocm)
        env.update(HOME=str(out), TMPDIR=tmp, XDG_CACHE_HOME=str(out / "cache"))
        write(out / "engine.json", engine)
        if native:
            write(out / "io.json", io)
            for name, record in calibration.items():
                write(out / name, record)
            command = meta_command(meta, out / "io.json", socket, io)
            if args.create_pool:
                subprocess.run([meta.with_name("ckv-pool"), "create", "--config", out / "io.json"],
                               env=env, check=True)
            child = stack.enter_context(process(
                command,
                out / "meta.log", env, shutdown_timeout=120
            ))
            wait_for(child, lambda: metadata_ready(socket), 600)
        else:
            profile, offload = baselines.profile(args.system, pool, io)
            write(out / "lmcache.yaml", profile)
            env.update(offload, LMCACHE_CONFIG_FILE=str(out / "lmcache.yaml"),
                       LMCACHE_USE_EXPERIMENTAL="True", LMCACHE_TRACK_USAGE="false")
            if args.system == "mooncake":
                write(out / "offload.json", offload)
                baselines.start_mooncake(stack, out, env)
        if args.workload == "vllm_benchmark":
            from benchmarks.vllm_benchmark import runner as offline

            rows = offline.measure(out, env, binding, cfg["prompt_tokens"])
        else:
            rows = sharegpt.measure(out, engine, env, binding, args.sharegpt, args.history, args.port)
    if native and child.returncode:
        raise RuntimeError("metadata shutdown failed, see meta.log")
    # Both runners verify the effective process mask before sending requests.
    run.update(cpu_affinity=binding[1], **initial_cache(out, run))
    write(out / "run.json", run)
    write(out / "requests.json", rows)
    summary = summarize(rows, args.workload, read(out / "timing.json"))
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
