# Figures 7–8 · Prefill latency and KVCache loading bandwidth

Use the [host setup](../) and [baseline builds](../patches/).
Place the following weights under `MODEL_ROOT`. The local DeepSeek name differs from upstream.

| Model | Local directory |
| --- | --- |
| [Qwen/Qwen2.5-14B](https://huggingface.co/Qwen/Qwen2.5-14B) | `Qwen2.5-14B` |
| [deepseek-ai/DeepSeek-V2-Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite) | `deepseek-V2-Lite-16b` |
| [Qwen/Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) | `Qwen3-30B-A3B` |

Choose one model (`qwen2.5`, `deepseek` or `qwen3`) and one workload per run.

- `sharegpt` uses `ShareGPT_V3_unfiltered_cleaned_split.json` from
  [ShareGPT Vicuna](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered).
- `vllm` generates the vLLM benchmark prompts locally.

The Coding Agent trace is private and is excluded from the public experiments.

```bash
export MODEL_ROOT=/path/to/models
export SHAREGPT=/path/to/ShareGPT_V3_unfiltered_cleaned_split.json
run=(python AE/Figure7-8/run.py qwen2.5 sharegpt)

# Verify AE/bdev.json first. The driver recreates the scratch pool.
export AE_IO_MASK=0x3
export AE_SNAPSHOT_CORE=2
"${run[@]}" cascadekv --allow-raw-nvme

# Filesystem mode for the SSD baselines
for backend in cpu disk gds mooncake; do
  "${run[@]}" "$backend" || break
done
"${run[@]}" report
```

Use the same `OUT` across backends and keep ShareGPT histories private.

## Memory per rank

Disk uses a 50 GiB host pool. Mooncake splits the same budget into a
38 GiB LMCache allocator, a 10 GiB store segment and 1 GiB each for the
client and SSD offload buffers. Both ranks initialize storage, including
for MLA. These budgets exclude model weights and runtime overhead.

CascadeKV uses 25 GiB of private staging. The CPU-only baseline keeps its
100 GiB pool per active rank. Pure GDS uses a 12 GiB registered GPU buffer
and bypasses the CPU cache.

## Results

Reports are in `$OUT/7-8/<model>/<workload>/`.

**Figure 7** (`prefill.csv`) reports mean prefill latency (first scheduling to
first token), engine TTFT (queue entry to first token) and prefill reduction
(%) against each baseline. Latencies are in ms.

### Figure 8 bandwidth

`bandwidth.csv` reports two metrics in GiB/s.

- **SSD read bandwidth** measures KVCache throughput from SSDs to CPU memory
  while at least one SSD read is outstanding. GDS reads directly into GPU memory.
- **End-to-end KVCache loading bandwidth** measures throughput from storage
  to GPU memory while an SSD read or an associated GPU transfer is in flight.

Both metrics use bytes read from SSDs. Timing ends when the host observes
completion. Overlaps count once across ranks. Idle gaps, writes and CPU-only
hits are excluded.

LMCache CPU reports only end-to-end bandwidth from CPU to GPU memory.
For MLA, source bytes count once. Host timing covers the upload, broadcast
submission and GPU placement. Asynchronous broadcast work between these
intervals may be missed. No extra GPU synchronization is added.

For ShareGPT, `all` includes 17,402 fill requests and 324 replay requests.
Use `fill` or `replay` for each phase. Each backend saves `bandwidth.json`
and raw timings.
