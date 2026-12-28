# Figure 9 · Prefill latency by stage

[Claims and expected runtimes](../README.md#claims-and-expected-runtimes) · 5–20 min per stage, 4–5 h for all 24 cases.

Use the [same environment and inputs](../Figure7-8/). The public scripts
support only ShareGPT and the vLLM benchmark. The Coding Agent trace is
private and cannot be released.
Verify [the four SSD addresses](../bdev.json). Each stage starts its own
`ckv-meta` and recreates the scratch pool.

```bash
(
  set -e
  run=(python AE/Figure9/run.py qwen2.5 sharegpt)
  for stage in base cc cc_scheduler full; do
    "${run[@]}" "$stage" --allow-raw-nvme
  done
  "${run[@]}" report
)
```

All four stages disable vLLM GPU prefix caching (`enable_prefix_caching=false`)
to isolate KVCache reuse from host memory and SSDs. They use synchronous
KVCache restores, synchronous vLLM scheduling and 25 GiB of private staging
per rank. Use a new `OUT` for this experiment.

| Stage | Cumulative changes |
| --- | --- |
| `base` | Serial reads and writes. Each request waits for all blocks on the CPU before GPU copies. |
| `cc` | Allow concurrent requests. Each request still reads one block at a time. |
| `cc_scheduler` | Keep cross-request concurrency and add the read-biased I/O scheduler, batched writeback and GPU snapshots. |
| `full` | Pipeline chunked SSD reads with GPU copies at QD 4 per rank. |

After batched writeback, `cc_scheduler` and `full` keep committed blocks in
host staging until a writer needs the space.

Only `full` uses the [per-rank chunk sizes](../Figure7-8/README.md#block-and-chunk-sizes).
The other stages read whole blocks at QD 1 per request. Compare stages
within Figure 9 because Figures 7–8 enable GPU prefix caching.

For both public workloads, the archived Qwen2.5 and DeepSeek results
use an earlier build for the first three stages than for `full`.

`$OUT/9/<model>/<workload>/prefill.csv` reports mean prefill latency
and engine TTFT in ms, plus mean TPOT in ms/token. Positive percentages
indicate lower prefill latency relative to `base` or the preceding stage.
