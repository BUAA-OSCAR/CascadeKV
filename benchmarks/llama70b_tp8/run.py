# SPDX-License-Identifier: Apache-2.0
"""Run the 90 distinct prompt experiment, with separate Fill and Query timing."""

import argparse
import contextlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from benchmarks.common import ROOT, read
from benchmarks.common.metrics import token_hash, tpot_ms

SYSTEMS = ("spdk", "io_uring", "lmcache", "mooncake", "fastfile")
N = 90
TP = 8
NAMESPACE = "benchmark-Llama-3.3-70B-Instruct-vllm_benchmark-32k90"


def prompts():
    rng = random.Random(20260908)
    items = []
    for i in range(N):
        child = random.Random(rng.randrange(1 << 62) ^ i)
        items.append([child.randrange(1000, 21000) for _ in range(32768)])
    random.Random(20260903).shuffle(items)
    return items


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def wait_for_writes(stat, checks):
    prev = None
    stable = 0
    for _ in range(120):
        time.sleep(2)
        current = stat.read_text().split()[6]
        stable = stable + 1 if current == prev else 0
        if stable >= checks:
            return
        prev = current
    raise RuntimeError("Storage writes have not settled. Check for other workloads.")


def measure(out, generate, stat=None):
    out.mkdir(exist_ok=True)
    before = int(stat.read_text().split()[2]) if stat else None
    start = time.monotonic_ns()
    answers = generate()
    end = time.monotonic_ns()
    if stat:
        save(
            out / "summary.json",
            {"md_read_gib": (int(stat.read_text().split()[2]) - before) / 2097152},
        )
    save(out / "timing.json", {"all": [start, end]})
    return answers


def vllm_worker(args, root):
    from vllm import LLM, SamplingParams

    ckv = args.system in ("spdk", "io_uring")
    cfg = {"kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both"}
    if ckv:
        cfg.update(
            kv_connector="CascadeKVConnector",
            kv_connector_module_path="cascadekv.connector",
            kv_connector_extra_config={
                "io_config": str(args.profile),
                "metadata_socket": os.environ["CKV_BENCH_SOCKET"],
                "cache_namespace": NAMESPACE,
                "async_restore": True,
            },
        )
    opts = {
        "model": str(args.model),
        "tensor_parallel_size": TP,
        "dtype": "bfloat16",
        "gpu_memory_utilization": 0.90,
        "max_num_seqs": 64,
        "max_model_len": 33024,
        "block_size": 16,
        "enable_prefix_caching": True,
        "async_scheduling": False,
        "kv_transfer_config": cfg,
        "enforce_eager": True,
        "disable_log_stats": False,
        "cpu_offload_gb": 0,
        "trust_remote_code": False,
    }
    save(root / ("engine-" + args.phase + ".json"), opts)
    batch = [{"prompt_token_ids": p} for p in prompts()]
    engine = LLM(**opts)
    params = SamplingParams(
        temperature=0, ignore_eos=True, min_tokens=16, max_tokens=16
    )
    for phase in [args.phase] if ckv else ["fill", "query"]:
        if phase == "query":
            if ckv:
                if (
                    "recovered 11520 committed blocks"
                    not in (root / "query-meta.log").read_text()
                ):
                    raise RuntimeError(
                        "Expected 11,520 committed blocks in the dedicated pool"
                    )
            else:
                wait_for_writes(args.stat, 6)
                if not engine.reset_prefix_cache(
                    reset_running_requests=False, reset_connector=False
                ):
                    raise RuntimeError("vLLM prefix cache reset failed")
        out = root / phase
        answers = measure(
            out,
            lambda: engine.generate(batch, params, use_tqdm=False),
            None if ckv else args.stat,
        )
        rows = []
        for p, o in zip(batch, answers, strict=True):
            s = o.metrics
            ids = list(o.outputs[0].token_ids)
            if not (
                o.finished
                and len(ids) == 16
                and s
                and s.scheduled_ts > 0
                and o.prompt_token_ids == p["prompt_token_ids"]
            ):
                raise RuntimeError("Invalid vLLM response")
            rows.append(
                {
                    "sha256": token_hash(o.prompt_token_ids),
                    "ids": ids,
                    "cached": o.num_cached_tokens,
                    "prefill_ms": 1000 * (s.first_token_ts - s.scheduled_ts),
                    "ttft_ms": 1000 * (s.first_token_ts - s.queued_ts),
                    "tpot_ms": tpot_ms(s.last_token_ts - s.first_token_ts, 16),
                }
            )
        save(out / "rows.json", rows)
    time.sleep(7 if ckv else 3)


def fastfile_worker(args, root):
    import sglang as sgl

    opts = {
        "model_path": str(args.model),
        "tp_size": 8,
        "mem_fraction_static": 0.90,
        "context_length": 33024,
        "max_running_requests": 64,
        "disable_prefill_cuda_graph": True,
        "disable_decode_cuda_graph": True,
        "disable_overlap_schedule": True,
        "attention_backend": "triton",
        "chunked_prefill_size": 8192,
        "page_size": 256,
        "enable_metrics": True,
        "enable_cache_report": True,
        "enable_hierarchical_cache": True,
        "hicache_storage_backend": "fast_file",
        "hicache_host_memory_mode": "buffer_only",
        "hicache_size": 21,
        "hicache_write_policy": "write_through",
        "hicache_storage_prefetch_policy": "wait_complete",
        "hicache_mem_layout": "page_first_direct",
        "hicache_io_backend": "direct",
        "hicache_storage_backend_extra_config": json.dumps(
            {"read_workers": 32, "max_size": 1024 * 2**30}
        ),
        "dtype": "bfloat16",
        "log_level": "info",
    }
    save(root / ("engine-" + args.phase + ".json"), opts)
    batch = prompts()
    params = {
        "temperature": 0,
        "ignore_eos": True,
        "min_new_tokens": 16,
        "max_new_tokens": 16,
    }
    engine = sgl.Engine(**opts)
    try:
        out = root / args.phase
        answers = measure(
            out,
            lambda: engine.generate(input_ids=batch, sampling_params=params),
            args.stat,
        )
        (out / "raw.json").write_text(json.dumps(answers, default=str))
        rows = []
        for p, answer in zip(batch, answers, strict=True):
            m = answer["meta_info"]
            tt = m["first_token_latency"]
            rows.append(
                {
                    "sha256": token_hash(p),
                    "ids": answer["output_ids"],
                    "cached": m["cached_tokens"],
                    "prompt": m["prompt_tokens"],
                    "prefill_ms": 1000 * m["prefill_latency"],
                    "ttft_ms": 1000 * tt,
                    "tpot_ms": tpot_ms(m["e2e_latency"] - tt, 16),
                }
            )
        save(out / "rows.json", rows)
        if args.phase == "fill":
            wait_for_writes(args.stat, 7)
    finally:
        engine.shutdown()


@contextlib.contextmanager
def metadata(args, root, env):
    sock = env["TMPDIR"] + "/s"
    env["CKV_BENCH_SOCKET"] = sock
    with (root / (args.phase + "-meta.log")).open("w") as log:
        proc = subprocess.Popen(
            ["ckv-meta", args.profile, sock],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
        )
        try:
            for _ in range(2400):
                if proc.poll() is not None:
                    raise RuntimeError("ckv-meta failed, see " + log.name)
                if os.path.exists(sock):
                    break
                time.sleep(0.05)
            else:
                raise TimeoutError("ckv-meta startup")
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
            if proc.wait(timeout=120):
                raise RuntimeError("ckv-meta failed, see " + log.name)


def launch(args, root):
    ckv = args.system in ("spdk", "io_uring")
    if subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
    ).strip():
        raise RuntimeError("GPUs are in use")
    if ckv:
        profile = read(args.profile)
        if (
            profile["backend"] != args.system
            or profile["ranks"] != TP
            or profile["read_qd"] != 4
            or profile["capacity_gib"] != 1024
            or profile["read_priority"]
        ):
            raise ValueError("Check backend, TP, capacity, QD and read priority")
    if args.phase == "query":
        if not (root / "fill.ok").exists() or (root / "query").exists():
            raise ValueError("Need a completed Fill and a fresh Query directory")
        if read(root / "experiment.json") != args.settings:
            raise ValueError("Use the same model and storage settings as Fill")
    else:
        root.mkdir(parents=True, exist_ok=False)
        save(root / "experiment.json", args.settings)
        if not ckv:
            args.cache.mkdir()
    with (
        tempfile.TemporaryDirectory(dir="/tmp", prefix="l8-") as ipc,
        contextlib.ExitStack() as stack,
    ):
        env = dict(os.environ, TMPDIR=ipc, VLLM_RPC_BASE_PATH=ipc)
        if ckv:
            stack.enter_context(metadata(args, root, env))
            (root / args.phase).mkdir()
            env["AE_BANDWIDTH_DIR"] = str(root / args.phase)
        elif args.system == "fastfile":
            env["SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR"] = str(args.cache)
            if args.phase == "query":
                files = 0
                for path in args.cache.rglob("*.bin"):
                    with path.open("rb", buffering=0) as f:
                        os.fdatasync(f.fileno())
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                        files += 1
                if not files:
                    raise ValueError("Empty FastFile cache")
                env.update(
                    L8_READ_TRACE=str(root),
                    PYTHONPATH=str(Path(__file__).parent / "trace")
                    + os.pathsep
                    + env["PYTHONPATH"],
                )
        else:
            import yaml

            from benchmarks.common import baselines

            # These constants apply only to this isolated benchmark controller.
            baselines.SSD_HOST_GIB = 20
            baselines.MOONCAKE_SEGMENT_GIB = 14
            conf, extras = baselines.profile(
                args.system, args.cache, {"ranks": TP, "capacity_gib": 1024}
            )
            config = root / "lmcache.yaml"
            config.write_text(yaml.safe_dump(conf))
            env.update(
                AE_BANDWIDTH_DIR=str(root), LMCACHE_CONFIG_FILE=str(config), **extras
            )
            if args.system == "mooncake":
                baselines.start_mooncake(stack, root, env)
        with (
            root / ("engine.log" if args.phase == "both" else args.phase + ".log")
        ).open("w") as out:
            subprocess.run(
                [sys.executable, "-u", __file__, *sys.argv[1:], "--worker"],
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                check=True,
            )
    (root / (args.phase + ".ok")).touch()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("system", choices=SYSTEMS)
    p.add_argument("phase", choices=("fill", "query", "both"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--profile", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument(
        "--device", default="md127", help="Linux block device for disk statistics"
    )
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if (args.system in ("lmcache", "mooncake")) != (args.phase == "both"):
        p.error(
            "Use both for LMCache/Mooncake and separate fill/query for other systems"
        )
    args.model = args.model.absolute()
    if not (args.model / "config.json").is_file():
        p.error("Provide local weights")
    args.stat = Path("/sys/class/block") / args.device / "stat"
    if args.system in ("spdk", "io_uring"):
        if not args.profile or args.cache:
            p.error("Use --profile for CascadeKV")
        args.profile = args.profile.resolve(strict=True)
    else:
        if not args.cache or args.profile:
            p.error("Use --cache for baselines")
        args.cache = args.cache.absolute()
        dev = os.stat(args.cache.parent).st_dev
        if (
            not args.stat.exists()
            or (args.stat.parent / "dev").read_text().strip()
            != f"{os.major(dev)}:{os.minor(dev)}"
        ):
            p.error("Cache parent must be on --device")
    root = args.out.resolve() / args.system
    args.settings = {
        "model": str(args.model),
        "profile": read(args.profile) if args.profile else None,
        "cache": str(args.cache) if args.cache else None,
    }
    if args.worker:
        (fastfile_worker if args.system == "fastfile" else vllm_worker)(args, root)
    else:
        os.environ.update(
            PYTHONPATH=str(ROOT) + os.pathsep + os.getenv("PYTHONPATH", ""),
            PYTHONHASHSEED="0",
            OMP_NUM_THREADS="1",
            VLLM_WORKER_MULTIPROC_METHOD="spawn",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            VLLM_NO_USAGE_STATS="1",
            LMCACHE_TRACK_USAGE="false",
        )
        launch(args, root)


if __name__ == "__main__":
    main()
