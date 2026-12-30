"""Construct LongQA commands and profiles without starting services."""

import json
import sys
from pathlib import Path

from ..common import GIB, ROOT, read
from .phases import service_profile

HERE = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples"
MODELS = {"qwen": "qwen2.5-14b", "deepseek": "deepseek-v2-lite"}
SYSTEMS = {"cascadekv": "ck", "lmcache": "lm", "fast_file": "sg"}


def plan(a, out, b, baseline, port):
    m = a.model
    model = str(a.model_dir)
    pool = a.pool_dir or a.ssd_dir / out.name
    url = f"http://127.0.0.1:{port}"
    meta = None
    files = {}
    env = {}
    common = [
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--served-model-name",
        m,
    ]
    if b == "sg":
        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            model,
            "--tp-size",
            "1",
            "--mem-fraction-static",
            "0.93",
            "--context-length",
            "33024",
            "--max-running-requests",
            "64",
            "--disable-prefill-cuda-graph",
            "--disable-decode-cuda-graph",
            "--disable-overlap-schedule",
            "--attention-backend",
            "triton",
            "--chunked-prefill-size",
            "8192",
            "--page-size",
            "256",
            "--enable-metrics",
            "--enable-cache-report",
        ] + common
        if not baseline:
            cmd[1:3] = [str(HERE / "sg_entry.py")]
            env["SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR"] = str(pool)
            cmd += [
                "--enable-hierarchical-cache",
                "--hicache-storage-backend",
                "fast_file",
                "--hicache-host-memory-mode",
                "cache",
                "--hicache-size",
                str(39 * GIB / 1e9),
                "--hicache-write-policy",
                "write_through",
                "--hicache-storage-prefetch-policy",
                "wait_complete",
                "--hicache-mem-layout",
                "page_first_direct",
                "--hicache-io-backend",
                "direct",
                "--hicache-storage-backend-extra-config",
                json.dumps({"read_workers": 32, "max_size": 512 * GIB}),
            ]
    else:
        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            model,
            "--tensor-parallel-size",
            "1",
            "--gpu-memory-utilization",
            "0.93",
            "--max-model-len",
            "33024",
            "--max-num-seqs",
            "64",
            "--enforce-eager",
            "--enable-prefix-caching",
            "--no-async-scheduling",
            "--block-size",
            "16",
            "--enable-prompt-tokens-details",
            "--disable-uvicorn-access-log",
        ] + common
        if a.rocm:
            cmd += ["--attention-backend", "TRITON_MLA" if m == "deepseek" else "TRITON_ATTN"]
        if not baseline:
            if b == "ck":
                example = EXAMPLES / MODELS[m]
                io = service_profile(a, read(example / "benchmark.json")["io"], pool)
                files["io.json"] = io
                files.update(a.calibration)
                meta = [
                    str(a.ckv_prefix / "bin/ckv-meta"),
                    str(out / "io.json"),
                    str(out / "meta.sock"),
                ]
                kv = read(example / "connector.json")
                kv["kv_connector_extra_config"].update(
                    io_config=str(out / "io.json"),
                    metadata_socket=str(out / "meta.sock"),
                    cache_namespace="ae-qwen2.5" if m == "qwen" else "ae-deepseek",
                )
            else:
                files["lmcache.yaml"] = {
                    "chunk_size": 256,
                    "local_cpu": True,
                    "max_local_cpu_size": 48,
                    "use_layerwise": False,
                    "save_unfull_chunk": True,
                    "py_enable_gc": False,
                    "local_disk": "file://" + str(pool),
                    "max_local_disk_size": 512,
                    "extra_config": {
                        "use_odirect": True,
                        "save_only_first_rank": False,
                    },
                    "lookup_server_worker_ids": [0],
                }
                env["LMCACHE_CONFIG_FILE"] = str(out / "lmcache.yaml")
                kv = {"kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both"}
            cmd += ["--kv-transfer-config", json.dumps(kv)]
    return {
        "cmd": cmd,
        "meta": meta,
        "files": files,
        "env": env,
        "backend": b,
        "baseline": baseline,
        "url": url,
    }
