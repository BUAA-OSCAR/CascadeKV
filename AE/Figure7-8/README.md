# Figures 7–8 · Prefill latency and KVCache loading bandwidth

[Claims and expected runtimes](../README.md#claims-and-expected-runtimes) · 5–30 min per case, 5–7 h for both figures together.

[Compare the submitted and standalone CascadeKV results](../README.md#implementation-comparison).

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

The public scripts cover only these two workloads. The Coding Agent trace
is private and cannot be released.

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

## TP2 memory budgets

| Backend | Host budget | Allocation |
| --- | ---: | --- |
| LMCache CPU | 200 GiB | Qwen uses 100 GiB per rank. DeepSeek MLA uses one 200 GiB pool on rank 0. |
| LMCache Disk | 100 GiB | 50 GiB per rank |
| Mooncake | 100 GiB | Per rank, 10 GiB for LMCache, 38 GiB for the store and 1 GiB each for client and SSD offload buffers |
| CascadeKV | 50 GiB | 25 GiB of private staging per rank |
| LMCache GDS | No CPU cache | 12 GiB of registered GPU memory per rank |

Budgets exclude model weights, shared staging and runtime overhead.
Mooncake writes one KVCache block per SSD bucket (`MOONCAKE_OFFLOAD_BUCKET_KEYS_LIMIT=1`).

## DeepSeek block alignment

For DeepSeek-V2-Lite, a BF16 MLA token occupies 27 × 576 × 2 = 31,104 bytes
per rank. A full 256-token block is 7,776 KiB, exactly 1,944 × 4 KiB.
LMCache Disk also saves partial blocks (`save_unfull_chunk: true`).
With a 4 KiB filesystem block, only lengths divisible by 32 tokens pass
its size check for `O_DIRECT`. Other tails use buffered I/O. ShareGPT turns
have variable lengths, while a 100,000-token prompt leaves an aligned
160-token tail. Count positive read records in `worker-*.bin` and compare
their byte lengths with the alignment warnings in the engine log.

## Results

Reports are in `$OUT/7-8/<model>/<workload>/`.

**Figure 7** (`prefill.csv`) reports mean prefill latency (first scheduling to
first token), engine TTFT (queue entry to first token) and prefill reduction
(%) against each baseline. Latencies are in ms.

### Figure 8 bandwidth

`bandwidth.csv` reports two bandwidth metrics in GiB/s and mean TPOT in
ms/token for each phase. For each request, `tpot_ms` is the engine time
from the first to the last output token divided by 15 for a 16-token
completion. Each request contributes equally, including cache misses.
`requests.json` stores per-request values and `prefill.csv` includes the
overall mean. Older runs without decode timings leave TPOT blank.

- **SSD read bandwidth** measures KVCache throughput from SSDs to CPU memory
  while at least one SSD read is outstanding. GDS reads directly into GPU memory.
- **End-to-end KVCache loading bandwidth** measures throughput from storage
  to GPU memory while an SSD read or an associated GPU transfer is in flight.

Both metrics use bytes read from SSDs. Timing ends when the host observes
completion. Overlaps count once across ranks. Idle gaps, writes and CPU-only
hits are excluded.

LMCache CPU reports only CPU-to-GPU loading bandwidth. For Qwen, count
the bytes copied per rank after skipping tokens already cached by vLLM,
including any cached prefix inside the first LMCache chunk.
When all CPU lookups miss, Figure 7 retains the latencies and Figure 8
reports N/A for loading bandwidth.

For MLA, source bytes count once. Host timing covers the upload, broadcast
submission and GPU placement. Asynchronous broadcast work between these
intervals may be missed. No extra GPU synchronization is added.

For ShareGPT, `all` includes 17,402 fill requests and 324 replay requests.
Use `fill` or `replay` for each phase. Each backend saves `bandwidth.json`
and raw timings.
