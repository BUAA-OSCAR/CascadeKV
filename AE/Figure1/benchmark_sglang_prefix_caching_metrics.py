"""Measure exactly one HiCache replay after evicting the GPU and CPU copies."""

import json
import os
import random
import sys
import time
from pathlib import Path


def prompts(count, length, seed):
    rng = random.Random(seed)
    for i in range(count):
        r = random.Random(rng.randrange(1 << 62) ^ i)
        yield [1000 + r.randrange(20000) for _ in range(length)]


def main(model, out, config, host_gib, max_tokens, evictions, settle):
    os.environ["SGLANG_HICACHE_MOONCAKE_CONFIG_PATH"] = config
    from sglang.srt.entrypoints.engine import Engine

    (ids,) = json.loads((out / "prompt-trace.json").read_text())["prompts"]
    sampling = dict(temperature=0, max_new_tokens=1, ignore_eos=True)
    engine = Engine(
        model_path=model,
        tp_size=2,
        trust_remote_code=True,
        enable_metrics=True,
        log_level="info",
        max_running_requests=1,
        page_size=64,
        sampling_backend="pytorch",
        grammar_backend="none",
        disable_cuda_graph=True,
        random_seed=0,
        max_total_tokens=int(max_tokens),
        context_length=len(ids) + 256,
        mem_fraction_static=0.90,
        enable_hierarchical_cache=True,
        hicache_size=int(host_gib),
        hicache_write_policy="write_through",
        hicache_io_backend="kernel",
        hicache_storage_backend="mooncake",
        hicache_mem_layout="page_first",
        hicache_storage_prefetch_policy="wait_complete",
    )
    rows = []
    try:
        engine.generate(
            input_ids=next(prompts(1, 1024, 9000001)),
            sampling_params=sampling,
            rid="excluded-warmup",
        )
        time.sleep(2)
        for cycle in range(2):
            if cycle:
                time.sleep(5)
                for i, tokens in enumerate(prompts(int(evictions), len(ids), 1000003)):
                    engine.generate(
                        input_ids=tokens,
                        sampling_params=sampling,
                        rid=f"eviction-0-{i}",
                    )
                time.sleep(float(settle))
            (result,) = engine.generate(
                input_ids=[ids], sampling_params=[sampling], rid=[f"measured-{cycle}-0"]
            )
            meta = result["meta_info"]
            if meta["completion_tokens"] != 1:
                raise ValueError("incomplete generation")
            rows.append(
                {
                    k: meta.get(k)
                    for k in (
                        "prompt_tokens",
                        "completion_tokens",
                        "cached_tokens",
                        "cached_tokens_details",
                    )
                }
            )
    finally:
        engine.shutdown()
    (out / "request-results.json").write_text(
        json.dumps(dict(num_unique_prompts=1, repeat_count=2, requests=rows), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), *sys.argv[3:])
