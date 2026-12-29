# SPDX-License-Identifier: Apache-2.0
"""Request identity, token latency and phase summaries for comparable runs."""

import hashlib
import json
import math
import statistics
from array import array


def token_hash(tokens):
    return hashlib.sha256(array("I", tokens)).hexdigest()


def tpot_ms(decode_seconds, tokens):
    # The first token ends prefill. Only the remaining tokens span decode.
    return 1000 * decode_seconds / (tokens - 1)


def phase_times(workload, timing):
    """Measure elapsed wall time separately from the sum of workload phases."""
    names = ("fill", "replay") if workload == "sharegpt" else ("all",)
    if timing is None:  # Historical results did not capture wall-clock bounds.
        return {name: dict(total_time_s=None, workload_time_s=None) for name in (*names, "all")}
    if set(timing) != set(names):
        raise ValueError("unexpected timing phases")
    first = previous = None
    elapsed = 0
    result = {}
    for phase in names:
        start, end = timing[phase]
        if (type(start) is not int or type(end) is not int or not 0 <= start < end
                or (previous is not None and start < previous)):
            raise ValueError(f"invalid or overlapping {phase} timestamps")
        if first is None:
            first = start
        previous = end
        elapsed += end - start
        seconds = (end - start) / 1e9
        result[phase] = dict(total_time_s=seconds, workload_time_s=seconds)
    result["all"] = dict(total_time_s=(previous - first) / 1e9, workload_time_s=elapsed / 1e9)
    return result


def summarize(rows, workload="vllm_benchmark", timing=None):
    times = phase_times(workload, timing)
    phases = {"all": rows}
    if workload == "sharegpt":
        for phase, tag, count in (("fill", "populate", 17402), ("replay", "measure", 324)):
            group = [r for r in rows if r["request_id"].startswith(f"online-ae-{tag}-")]
            if len(group) != count:
                raise ValueError(f"incomplete {phase} timing records")
            phases[phase] = group
    expected = 17726 if workload == "sharegpt" else 90
    if len(rows) != expected or len({r["request_id"] for r in rows}) != expected:
        raise ValueError(f"expected {expected} distinct requests")
    if any(r["ttft_ms"] < r["prefill_ms"] for r in rows):
        raise ValueError("TTFT must include prefill")
    means = {}
    for phase, group in phases.items():
        means[phase] = {"requests": len(group), **times[phase]}
        for name in ("prefill_ms", "ttft_ms", "tpot_ms"):
            values = [r[name] for r in group]
            if not all(math.isfinite(x) and x > 0 for x in values):
                raise ValueError(f"invalid {name}")
            means[phase][name] = statistics.mean(values)
    keys = [(r["request_id"], r["sha256"]) for r in rows]
    return dict(**means["all"], phases=means,
                inputs=hashlib.sha256(json.dumps(keys).encode()).hexdigest())
