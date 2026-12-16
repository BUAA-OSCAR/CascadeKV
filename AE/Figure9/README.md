# Figure 9 · Prefill latency by stage

Use the [same environment and inputs](../Figure7-8/).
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

All four stages use synchronous KVCache restores and synchronous vLLM
scheduling. Each rank uses 25 GiB of private staging. Use a new `OUT`
for this experiment.

| Stage | Change from the previous stage |
| --- | --- |
| `base` | Serial reads and writes. Each request waits for all blocks on the CPU before GPU copies. |
| `cc` | Overlap requests while keeping one outstanding read per request. |
| `cc_scheduler` | Prioritize reads, batch writes and take GPU snapshots. Reuse committed blocks in staging until a writer needs the space. |
| `full` | Group reads by scheduling step and pipeline chunked SSD reads with GPU copies at QD 4 per rank. |

`$OUT/9/<model>/<workload>/prefill.csv` reports mean prefill latency and
engine TTFT in ms. Positive percentages indicate lower prefill latency
relative to Base or the preceding stage.
