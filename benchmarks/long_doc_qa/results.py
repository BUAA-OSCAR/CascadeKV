# SPDX-License-Identifier: Apache-2.0
"""Validate S3 measurements and emit a reusable JSON report."""

import argparse
import collections
import hashlib
import json
import math
import re
import statistics as st
import struct
from pathlib import Path

from examples.profiles import SPDK_READ_QD

from ..common import GIB, read
from .phases import TOKEN_BYTES, prompt_hashes


def stats(a):
    a = sorted(a)
    return {
        "mean": st.mean(a),
        "p50": st.median(a),
        "p95": a[math.ceil(len(a) * 0.95) - 1],
        "maximum": max(a),
    }


def prom(d, phase):
    r = {}
    if not (d / (phase + ".prom")).is_file():
        return None
    for line in (d / (phase + ".prom")).read_text().splitlines():
        if not line or line[0] == "#":
            continue
        try:
            k, v = line.rsplit(" ", 1)
            r[k] = float(v)
        except ValueError:
            pass
    return r


def analyze(d, primary, phase):
    case = d.name
    m, b = case.split("-")[:2]
    a, z = [read(d / ("query-" + f + ".json")) for f in ["before", "after"]]
    budget = read(d / "budget.json")
    assert a["mem"]["limit"] == z["mem"]["limit"] == budget["base"] + 50 * GIB
    times = read(d / "query-times.json")
    usages = read(d / "query-usage.json")
    n = len(times)
    warm = read(d / "warmup-usage.json") if phase == "full" else None
    assert n == len(usages) == (32 if m == "qwen" else 200) and all(x["successful"] for x in times)
    cnt = collections.Counter(x["hash"] for x in usages)
    assert len(cnt) == n // 2 and set(cnt.values()) == {2}
    if warm is not None:
        assert set(cnt) == {x["hash"] for x in warm}
    assert all(x["index"] == j for j, x in enumerate(usages))
    fingerprint = hashlib.sha256(" ".join(x["hash"] for x in usages).encode()).hexdigest()

    if phase == "full":
        log = (d / "client.log").read_text()
        j = json.loads(
            next(
                line
                for line in log.splitlines()
                if line.startswith('{"query_ttft_per_prompt"')
            )
        )
        duration = j["query_round_time_per_prompt"] * n
    else:
        duration = z["mono"] - a["mono"]
    inp = sum(v["usage"]["prompt_tokens"] for v in usages)
    outputs = [v["usage"]["completion_tokens"] for v in usages]
    e2e = [x["request_end"] - x["request_start"] for x in times]
    ttft = [x["ttft"] for x in times]
    tpot = [(e - t) / (out - 1) for e, t, out in zip(e2e, ttft, outputs) if out > 1]
    if phase == "full":
        assert abs(st.mean(ttft) - j["query_ttft_per_prompt"]) < 1e-6

    def delta(k, i):
        return z["disk"][k][i] - a["disk"][k][i]

    reads = {k: delta(k, 0) for k in a["disk"]}
    writes = {k: delta(k, 1) for k in a["disk"]}
    cpu = sum(v - a["cpu"].get(pid, 0) for pid, v in z["cpu"].items())
    mem = [json.loads(line) for line in (d / "memory.jsonl").read_text().splitlines()]
    qs = [x for phase, t, x in mem if phase == "query" and a["at"] <= t <= z["at"]] + [
        a["mem"],
        z["mem"],
    ]
    assert all(x["limit"] == budget["limit"] for p, t, x in mem)
    r = {
        "case": case,
        "model": m,
        "backend": b,
        "n": n,
        "success": n,
        "unique_prompts": len(cnt),
        "input_hash": fingerprint,
        "input_tokens": inp,
        "output_tokens": sum(outputs),
        "lengths": dict(collections.Counter(outputs)),
        "query_s": duration,
        "warmup_s": j["warmup_round_time_per_prompt"] * len(warm) if warm else None,
        "rps": n / duration,
        "output_tps": sum(outputs) / duration,
        "ttft_ms": stats([1000 * x for x in ttft]),
        "e2e_ms": stats([1000 * x for x in e2e]),
        "tpot_ms": stats([1000 * x for x in tpot]) if tpot else None,
        "device_reads": reads,
        "device_writes": writes,
        "read_GiB_req": reads[primary] / n / GIB if primary else None,
        "read_GiB_sec": reads[primary] / GIB / duration if primary else None,
        "cpu_cores": cpu / duration,
        "cpu_s_req": cpu / n,
        "cpu_pid_changed": set(a["cpu"]) != set(z["cpu"]),
        "base_GiB": budget["base"] / GIB,
        "limit_GiB": budget["limit"] / GIB,
        "peak_usage_GiB": max(x["usage"] for x in qs) / GIB,
        "peak_rss_shmem_GiB": max(x["rss"] + x["shmem"] for x in qs) / GIB,
        "peak_file_GiB": max(x["file"] for x in qs) / GIB,
        "avg_file_GiB": st.mean(x["file"] for x in qs) / GIB,
        "charge_fail_delta": z["mem"]["fail"] - a["mem"]["fail"],
        "drain": read(d / "drain.json") if warm else None,
    }
    for k in ["gpu", "cpu", "ssd", "external", "recomputed", "storage"]:
        r[k + "_pct"] = None
    if b != "sg":
        pre = prom(d, "warmup" if warm else "before_query")
        post = prom(d, "query")
        bysrc = (
            None
            if pre is None or post is None
            else {
                re.search('source="([^"]+)"', k)[1]: int(v - pre.get(k, 0))
                for k, v in post.items()
                if k.startswith("vllm:prompt_tokens_by_source_total{")
            }
        )
        r["prompt_sources"] = bysrc
        trace = []
        files = [p for p in d.glob("*.bin") if p.name.startswith(("rank-", "worker-"))]
        for p in files:
            trace.extend(
                (size, begin, end)
                for size, begin, end, _, _ in struct.iter_unpack("<5q", p.read_bytes())
                if size > 0 and a["mono"] * 1e9 <= end <= z["mono"] * 1e9
            )
        if files:
            r["native_read_bytes"] = sum(s for s, x, y in trace)
            r["native_reads"] = len(trace)
            r["native_read_tokens_equiv"] = r["native_read_bytes"] / TOKEN_BYTES[m]
        if (
            bysrc
            and {"local_cache_hit", "external_kv_transfer", "local_compute"} <= bysrc.keys()
            and abs(sum(bysrc.values()) - inp) <= n
        ):
            for k, pk in [
                ("gpu", "local_cache_hit"),
                ("external", "external_kv_transfer"),
                ("recomputed", "local_compute"),
            ]:
                r[k + "_pct"] = 100 * bysrc[pk] / inp
    else:
        ext = [(x.get("sglext") or {}).get("cached_tokens_details") for x in usages]
        if all(ext):
            for k, pk in [("gpu", "device"), ("cpu", "host"), ("storage", "storage")]:
                r[k + "_pct"] = 100 * sum(x.get(pk) or 0 for x in ext) / inp
            r["recomputed_pct"] = 100 - sum(r[k + "_pct"] for k in ["gpu", "cpu", "storage"])
    return r


def mla_restore(log):
    match = re.search(
        r"MLA restore=(scatter|batch_dma)\b[^\n]*?\bstreams=(\d+) depth=(\d+)\b", log
    )
    if not match:
        raise ValueError("Missing MLA restore mode and queue settings in engine.log")
    mode, streams, depth = match.groups()
    return f"{mode}, streams={streams}, depth={depth}"


def verify(d, require_status):
    if require_status and d.with_suffix(".rc").read_text().strip() != "0":
        raise ValueError(f"failed run: {d}")
    p = read(d / "parameters.json")

    phase = p.get("phase", "full")
    m, b = d.name.split("-")[:2]
    cfg = p["args"]
    assert cfg["num_documents"] == (16 if m == "qwen" else 100)
    warm, query = prompt_hashes(
        cfg["num_documents"],
        cfg["document_length"],
        cfg["repeat_count"],
        cfg["shuffle_seed"],
    )
    for stage, expected in (("warmup", warm), ("query", query)):
        if (phase == "query" and stage == "warmup") or (
            phase == "fill" and stage == "query"
        ):
            continue
        usages = read(d / (stage + "-usage.json"))
        assert all(x["usage"]["prompt_tokens"] >= 32768 for x in usages)
        assert [x["hash"] for x in usages] == expected, f"{stage} input mismatch"
        times = read(d / (stage + "-times.json"))
        assert len(times) == len(usages) and all(x["successful"] for x in times)
    assert [
        cfg[k]
        for k in (
            "max_inflight_requests",
            "repeat_mode",
            "repeat_count",
            "shuffle_seed",
            "document_length",
            "output_len",
        )
    ] == [4, "random", 2, 0, 32768, 16]
    pool = read(d / "pool.json") if (d / "pool.json").exists() else {}
    if (d / "launch.json").exists():
        launch = read(d / "launch.json")
        pool.update({k: launch[k] for k in ("accelerator", "gpu_model") if k in launch})
    if b == "ck":
        io = read(d / "io.json")
        pool["storage_backend"] = io["backend"]
        # Older profiles may omit read_qd or explicitly use a different depth.
        pool["read_qd"] = io.get("read_qd", SPDK_READ_QD if io["backend"] == "spdk" else 32)
    if phase == "fill":
        start, end = [read(d / f"warmup-{x}.json")["mono"] for x in ("before", "after")]
        drain = read(d / "drain.json")
        return {
            "case": d.name,
            "model": m,
            "backend": b,
            "phase": phase,
            "benchmark_sha256": p["sha256"],
            "n": len(warm),
            "success": len(warm),
            "warmup_hash": hashlib.sha256(" ".join(warm).encode()).hexdigest(),
            "warmup_s": end - start,
            "drain": drain,
            "warmup_including_drain_s": end - start + drain["seconds"],
            **pool,
        }
    # Original S3 captures predate the configurable device list.
    devices = p.get("devices", ["md126", "nvme9n1", "nvme10n1"])
    primary = devices[0] if devices else None
    members = devices[1:]
    r = analyze(d, primary, phase)
    r.update(phase=phase, **pool)
    if "devices" not in p:
        r["md_read_bytes"] = r["device_reads"][primary]
        r["nvme_read_bytes"] = sum(r["device_reads"][k] for k in members)
    snaps = [read(d / ("query-" + f + ".json")) for f in ("before", "after")]
    a, z = snaps
    assert set(a["proc_io"]) == set(z["proc_io"]) and not r["cpu_pid_changed"]
    r["proc_read_bytes"] = sum(v[0] - a["proc_io"][pid][0] for pid, v in z["proc_io"].items())
    r["member_read_bytes"] = sum(r["device_reads"][k] for k in members) if members else None
    if primary:
        r["primary_read_bytes"] = r["device_reads"][primary]
        assert r["primary_read_bytes"] > GIB and (
            not members or r["member_read_bytes"] == r["primary_read_bytes"]
        )
        r["disk_vs_process_delta_bytes"] = (
            r["primary_read_bytes"] - r["proc_read_bytes"]
        )
        assert abs(r["disk_vs_process_delta_bytes"]) < 100 * 2**20
        r["device_read_GiB"] = r["primary_read_bytes"] / GIB
        r["device_write_GiB"] = r["device_writes"][primary] / GIB
    r["peak_above_baseline_GiB"] = r["peak_usage_GiB"] - r["base_GiB"]
    if b == "sg":
        r["pool_setting_GiB"] = read(d / "effective.json")["host_GiB"]
    else:
        budget_bytes = read(d / "budget.json")["backend_pool"]
        r["pool_setting_GiB"] = None if budget_bytes is None else budget_bytes / GIB
    r["engine_log_gpu_KV_tokens"] = None
    log = (d / "engine.log").read_text(errors="replace")
    match = re.search(r"(?:GPU KV cache size: |KV Cache is allocated[^\n]*?#tokens: )([\d,]+)", log)
    if match:
        r["engine_log_gpu_KV_tokens"] = int(match[1].replace(",", ""))
    if b == "sg":
        assert "read_workers=32" in log and r["pool_setting_GiB"] == 39
        r["read_workers"] = 32
        counts = [
            (x.get("sglext") or {}).get("cached_tokens_details")
            for x in read(d / "query-usage.json")
        ]
        r["tier_reports"] = sum(bool(x) for x in counts)
        if all(counts):
            r["prompt_sources"] = {
                k: sum(x.get(k) or 0 for x in counts) for k in ("device", "host", "storage")
            }
    if b == "ck":
        if (not primary or phase == "query") and not r.get("native_read_bytes"):
            raise ValueError(
                "No CascadeKV reads during query, check pool and input identity"
            )
        if r.get("native_read_bytes"):
            r["native_read_GiB_sec"] = r["native_read_bytes"] / GIB / r["query_s"]
        details = [
            (x["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
            for x in read(d / "query-usage.json")
        ]
        if all(v is not None for v in details):
            r["cached_tokens"] = sum(details)
            r["cached_pct"] = 100 * sum(details) / r["input_tokens"]
        if m == "deepseek":
            r["restore"] = mla_restore(log)
    if b == "lm":
        conf = read(d / "lmcache.yaml")
        assert (
            conf["local_cpu"]
            and conf["extra_config"]["use_odirect"]
            and conf["max_local_cpu_size"] == 48
        )
    times = read(d / "query-times.json")
    seq = sorted((t[k], u) for t in times for k, u in [("request_start", 1), ("request_end", -1)])
    inflight = peak = 0
    for _, delta in seq:
        inflight += delta
        peak = max(peak, inflight)
    assert inflight == 0 and peak == 4
    r["client_peak_inflight"] = peak
    r["benchmark_sha256"] = p["sha256"]
    r["warmup_including_drain_s"] = r.pop("warmup_s")
    if phase == "full":
        r["warmup_s"] = (
            read(d / "warmup-after.json")["mono"] - read(d / "warmup-before.json")["mono"]
        )
        r["warmup_hash"] = hashlib.sha256(" ".join(warm).encode()).hexdigest()
        if primary:
            r["warmup_io_GiB_before_drain"] = {
                k: (
                    read(d / "warmup-after.json")["disk"][primary][i]
                    - read(d / "warmup-before.json")["disk"][primary][i]
                )
                / GIB
                for i, k in enumerate(["read", "write"])
            }
    r["query_start_unix"] = a["at"]
    r["query_end_unix"] = z["at"]
    return r


def report(paths, *, require_status=True):
    if not __debug__:
        raise RuntimeError("Run without -O to enable result validation")
    results = [verify(Path(d), require_status) for d in paths]
    assert len({r["benchmark_sha256"] for r in results}) == 1, "workload versions differ"
    for model in {r["model"] for r in results}:
        group = [r for r in results if r["model"] == model]
        for key in ("warmup_hash", "input_hash", "input_tokens"):
            assert len({r[key] for r in group if key in r}) <= 1, (
                f"{model}: mismatched {key}"
            )
    return {
        "benchmark": "LMCache Long Doc QA",
        "workload": "S3",
        "mode": "online /v1/completions, closed-loop",
        "max_inflight": 4,
        "repeat_count": 2,
        "repeat_mode": "random",
        "seed": 0,
        "document_length": 32768,
        "output_len": 16,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cases",
        nargs="+",
        type=Path,
        help="Successful case directories, including any retry suffix",
    )
    print(json.dumps(report(parser.parse_args().cases), indent=2))


if __name__ == "__main__":
    main()
