"""Run one cold request, drain writes, then replay the same token IDs once."""

import json
import os
import sys
import time
from pathlib import Path

from file_cache_utils import drop_file_page_cache


def main(model, out):
    from vllm import LLM, SamplingParams

    (ids,) = json.loads((out / "prompt-trace.json").read_text())["prompts"]
    engine = LLM(
        model=model,
        tensor_parallel_size=2,
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        trust_remote_code=True,
        max_num_seqs=1,
        max_model_len=len(ids) + 256,
        gpu_memory_utilization=0.90,
        seed=0,
        kv_transfer_config={"kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both"},
    )
    rows = []
    for phase in ("cold", "hit"):
        if phase == "hit":
            time.sleep(float(os.environ["LMCACHE_BENCH_COLD_SETTLE_SECONDS"]))
            root = os.getenv("LMCACHE_BENCH_DROP_FILE_CACHE_DIR")
            if root:
                files, size = drop_file_page_cache(Path(root))
                print(
                    "[FILE_PAGE_CACHE_DROP]",
                    json.dumps(dict(files=files, bytes=size), separators=(",", ":")),
                    flush=True,
                )
        (result,) = engine.generate(
            [dict(prompt_token_ids=ids)],
            SamplingParams(temperature=0, max_tokens=1),
            use_tqdm=False,
        )
        if len(result.outputs[0].token_ids) != 1:
            raise ValueError("incomplete generation")
        rows.append(dict(phase=phase, num_cached_tokens=result.num_cached_tokens))
    (out / "request-results.json").write_text(
        json.dumps(dict(num_unique_prompts=1, repeat_count=2, requests=rows), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
