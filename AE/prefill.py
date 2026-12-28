"""Shared prefill experiment and report entry points."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import bandwidth
from common import process, read, wait_for, write
from devices import AE
from prefill_backends import (
    BASELINES,
    MODELS,
    NATIVE_CASES,
    STAGES,
    port_open,
    snapshot_core,
    storage,
)
from prefill_workloads import VLLM_PROMPT_TOKENS, online_rows, sharegpt

CASES = {"7-8": BASELINES, "9": STAGES}
COUNTS = {"vllm": 90, "sharegpt": 17402 + 324}


def options(model, backend, connector, env):
    overrides = {}
    if model == "qwen3":
        overrides = dict(
            rope_scaling=dict(
                rope_type="yarn", factor=4.0, original_max_position_embeddings=40960
            ),
            max_position_embeddings=163840,
        )
    return dict(
        model=str(Path(env["MODEL_ROOT"]).resolve() / MODELS[model][0]),
        dtype="bfloat16",
        tensor_parallel_size=2,
        enforce_eager=True,
        trust_remote_code=True,
        gpu_memory_utilization=0.80 if backend == "gds" else 0.90,
        max_num_seqs=64,
        max_model_len=100256,
        enable_prefix_caching=backend not in STAGES,
        async_scheduling=False,
        hf_overrides=overrides,
        kv_transfer_config=connector,
    )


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


def measure(root, history, workload, config, env, *, prompt_tokens=VLLM_PROMPT_TOKENS):
    node = env.get("AE_NUMA_NODE", "0")
    mask = int(env.get("AE_IO_MASK", "0x3"), 0)
    # Reserve the same CPU set for all backends.
    cpu_root = Path(f"/sys/devices/system/node/node{node}")
    cpus = {int(p.name[3:]) for p in cpu_root.glob("cpu[0-9]*")} & os.sched_getaffinity(
        0
    )
    reserved = {i for i in range(mask.bit_length()) if mask & (1 << i)}
    reserved.add(snapshot_core(env, mask))
    if not reserved < cpus:
        raise ValueError("check AE_NUMA_NODE, AE_IO_MASK and AE_SNAPSHOT_CORE")
    binding = ",".join(map(str, sorted(cpus - reserved)))
    prefix = ["numactl", f"--physcpubind={binding}", f"--membind={node}"]
    if workload == "vllm":
        command = prefix + [
            sys.executable,
            str(AE / "prefill_workloads.py"),
            str(root),
            str(prompt_tokens),
        ]
        with (root / "engine.log").open("w") as log:
            subprocess.run(
                command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        return read(root / "offline.json")
    port = int(env.get("AE_PORT", "18019"))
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
        prompts = sharegpt(
            endpoint,
            config["model"],
            Path(env["SHAREGPT"]),
            history,
            root if env.get("AE_BANDWIDTH_DIR") else None,
        )
    return online_rows(log, prompts)


def summarize(rows, workload):
    keys = [(r["request_id"], r["sha256"]) for r in rows]
    values = [r["prefill_ms"] for r in rows]
    ttft = [r["ttft_ms"] for r in rows if "ttft_ms" in r]
    tpot = [r["tpot_ms"] for r in rows if "tpot_ms" in r]
    if tpot and (
        len(tpot) != len(rows) or any(not math.isfinite(t) or t <= 0 for t in tpot)
    ):
        raise ValueError("invalid or incomplete TPOT results")
    if ttft and (
        len(ttft) != len(rows)
        or any(not math.isfinite(t) or t < ms for t, ms in zip(ttft, values))
    ):
        raise ValueError("invalid or incomplete TTFT results")
    if (
        len(rows) != COUNTS[workload]
        or len({k for k, _ in keys}) != len(rows)
        or not all(math.isfinite(x) and x > 0 for x in values)
    ):
        raise ValueError("invalid or incomplete prefill results")
    return dict(
        requests=len(rows),
        inputs=hashlib.sha256(json.dumps(keys).encode()).hexdigest(),
        prefill_ms=statistics.mean(values),
        ttft_ms=statistics.mean(ttft) if ttft else None,
        tpot_ms=statistics.mean(tpot) if tpot else None,
    )


def phase_tpot(rows, workload, mean):
    if mean is None:
        return None
    result = {"all": mean}
    if workload == "sharegpt":
        for phase, tag in (("fill", "populate"), ("replay", "measure")):
            result[phase] = statistics.mean(
                r["tpot_ms"]
                for r in rows
                if r["request_id"].startswith(f"online-ae-{tag}-")
            )
    return result


def print_bandwidth(rows):
    def rate(value):
        return "N/A" if value in (None, "N/A") else f"{value:.3f} GiB/s"

    for row in rows:
        print(
            f"{row['case']}  {row['phase']}  SSD {rate(row['ssd_gib_s'])}"
            f"  E2E {rate(row['e2e_gib_s'])}"
        )


def print_chunk(root, workload):
    log = root / ("engine.log" if workload == "vllm" else "server.log")
    if not log.exists():
        return
    pattern = re.compile(
        r"CascadeKV rank (\d+) block=(\d+) target=\d+ chunk=(\d+) parts=(\d+) read_qd=(\d+)"
    )
    ranks = set()
    with log.open(errors="replace") as lines:
        for line in lines:
            if match := pattern.search(line):
                rank, block, chunk, parts, qd = map(int, match.groups())
                if rank in ranks:
                    continue
                ranks.add(rank)
                print(
                    f"CascadeKV rank {rank}  block {block / 2**20:g} MiB"
                    f"  chunk {chunk / 2**20:g} MiB  parts {parts}  QD {qd}"
                )
                if len(ranks) == 2:
                    break


def report(parent, figure, model, workload, *, backends=None, recompute=False):
    cases = backends or CASES[figure]
    output = parent / ("report-" + "-".join(cases)) if backends else parent
    summaries = {}
    phases = {}
    reference = None
    prefix_caching = figure == "7-8"
    for case in cases:
        root = parent / case
        result = read(root / "requests.json")
        config = read(root / "engine.json")
        if config.get("enable_prefix_caching") is not prefix_caching:
            raise ValueError(
                f"expected enable_prefix_caching={prefix_caching} for Figure {figure} ({case})"
            )
        if case in NATIVE_CASES:
            extra = config["kv_transfer_config"]["kv_connector_extra_config"]
            stage = "full" if case == "cascadekv" else case
            sync = extra.get("async_restore") is False and extra.get("stage") == stage
        else:
            # LMCache 0.4.3 defaults to synchronous loading in older runs.
            sync = (
                read(root / "lmcache.yaml").get("enable_async_loading", False) is False
            )
        if config.get("async_scheduling") is not False or not sync:
            raise ValueError(f"expected a synchronous Figure {figure} run for {case}")
        if (result["model"], result["workload"], result["case"]) != (
            model,
            workload,
            case,
        ):
            raise ValueError(f"wrong experiment for {case}")
        summary = summarize(result["rows"], workload)
        signature = (result["weights"], summary["inputs"])
        if reference is not None and reference != signature:
            raise ValueError(f"different model or input tokens for {case}")
        reference = signature
        summaries[case] = summary
        if recompute:
            if (
                case == "disk"
                and model.startswith("qwen")
                and config.get("tensor_parallel_size") == 2
            ):
                traces = list(root.glob("worker-*.bin"))
                if len(traces) != 2 or any(not p.stat().st_size for p in traces):
                    raise ValueError(
                        f"expected two nonempty Disk worker traces in {root}"
                    )
            phases[case] = phase_tpot(result["rows"], workload, summary["tpot_ms"])
    rows = []
    prev = None
    for name, summary in summaries.items():
        ms = summary["prefill_ms"]
        row = dict(case=name, requests=COUNTS[workload], prefill_ms=round(ms, 4))
        if figure == "9":
            row["vs_base_pct"] = round(
                100 * (1 - ms / summaries["base"]["prefill_ms"]), 3
            )
            row["vs_previous_pct"] = (
                round(100 * (1 - ms / prev), 3) if prev is not None else ""
            )
        else:
            row["cascadekv_gain_pct"] = (
                round(100 * (1 - summaries["cascadekv"]["prefill_ms"] / ms), 3)
                if name != "cascadekv" and "cascadekv" in summaries
                else ""
            )
        for metric in ("ttft_ms", "tpot_ms"):
            value = summary[metric]
            row[metric] = round(value, 4) if value is not None else ""
        rows.append(row)
        prev = ms
    output.mkdir(exist_ok=True)
    if figure == "7-8":
        rates = bandwidth.report(
            parent,
            cases,
            workload,
            recompute=phases if recompute else None,
            output=output,
        )
    with (output / "prefill.csv").open("w", newline="") as out:
        for stream in (out, sys.stdout):
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    if figure == "7-8":
        print(f"Input SHA256  {reference[1]}")
        if "cascadekv" in cases:
            print_chunk(parent / "cascadekv", workload)
        print_bandwidth(rates)


def main(figure):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("workload", choices=COUNTS)
    parser.add_argument("case", choices=(*CASES[figure], "report"))
    parser.set_defaults(backends=None, recompute=False)
    if figure == "7-8":
        parser.add_argument(
            "--backends",
            nargs="+",
            choices=BASELINES,
            help="report only the listed backends, in order",
        )
        parser.add_argument(
            "--recompute",
            action="store_true",
            help="recompute report bandwidth from raw traces without changing the case files",
        )
    parser.add_argument(
        "--allow-raw-nvme",
        action="store_true",
        help="initialize dedicated SSDs with AE/bdev.json",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="preview configuration without devices"
    )
    args = parser.parse_args()
    model, workload, case = args.model, args.workload, args.case
    if case != "report" and (args.backends or args.recompute):
        parser.error("--backends and --recompute require report")
    if args.backends and len(set(args.backends)) != len(args.backends):
        parser.error("list each backend only once")
    required = ["OUT"]
    if case != "report":
        required.append("MODEL_ROOT")
        if case in ("disk", "gds", "mooncake"):
            required.append("RAID_MOUNT")
        if workload == "sharegpt" and not args.dry_run:
            required.append("SHAREGPT")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        parser.error("set " + ", ".join(missing))
    out = Path(os.environ["OUT"]).resolve()
    parent = out / figure / model / workload
    if case == "report":
        report(
            parent,
            figure,
            model,
            workload,
            backends=args.backends,
            recompute=args.recompute,
        )
        return
    if not args.dry_run and (case in NATIVE_CASES) != args.allow_raw_nvme:
        parser.error(
            "use --allow-raw-nvme only for CascadeKV, after checking AE/bdev.json"
        )
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=os.environ.get("AE_GPUS", "0,1"),
        VLLM_ALLOW_LONG_MAX_MODEL_LEN="1",
        VLLM_NO_USAGE_STATS="1",
        PYTHONHASHSEED="0",
    )
    gpus = [gpu.strip() for gpu in env["CUDA_VISIBLE_DEVICES"].split(",")]
    if len(gpus) != 2 or not all(gpus) or gpus[0] == gpus[1]:
        parser.error("set AE_GPUS to two distinct GPU identifiers")
    for key in (
        "CASCADEKV_IO_TRACE",
        "LMCACHE_CONFIG_FILE",
        "MOONCAKE_CONFIG_PATH",
        "AE_BANDWIDTH_DIR",
        "MOONCAKE_URING_READ_METRICS",
        "MOONCAKE_OFFLOAD_LOCAL_STAGING",
        "MOONCAKE_OFFLOAD_LOCAL_HOST_COPY",
    ):
        env.pop(key, None)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp) if args.dry_run else parent / case
        if not args.dry_run:
            if workload == "sharegpt" and not Path(env["SHAREGPT"]).is_file():
                parser.error("set SHAREGPT to the original ShareGPT JSON file")
            if not (
                Path(env["MODEL_ROOT"]) / MODELS[model][0] / "config.json"
            ).is_file():
                parser.error("check MODEL_ROOT and the model directory name")
            root.mkdir(parents=True)
        if figure == "7-8" and not args.dry_run:
            env["AE_BANDWIDTH_DIR"] = str(root)
            if case == "mooncake":
                env["MOONCAKE_URING_READ_METRICS"] = "1"
        with storage(root, model, case, env, args.dry_run) as connector:
            config = options(model, case, connector, env)
            write(root / "engine.json", config)
            if args.dry_run:
                for path in sorted(root.iterdir()):
                    print(path.name, path.read_text())
                return
            rows = measure(root, out / "history" / model, workload, config, env)
    summary = summarize(rows, workload)
    write(
        root / "requests.json",
        dict(
            model=model,
            workload=workload,
            case=case,
            weights=config["model"],
            rows=rows,
        ),
    )
    if figure == "7-8":
        tpot = phase_tpot(rows, workload, summary["tpot_ms"])
        rates = bandwidth.measure(root, case, workload, tpot_ms=tpot)
        print(f"Input SHA256  {summary['inputs']}")
        if case == "cascadekv":
            print_chunk(root, workload)
        print_bandwidth(rates)
    elif case == "full":
        print_chunk(root, workload)
    print(
        f"{case}  {summary['requests']} requests  prefill {summary['prefill_ms']:.4f} ms  "
        f"TTFT {summary['ttft_ms']:.4f} ms  TPOT {summary['tpot_ms']:.4f} ms/token"
    )
