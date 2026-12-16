# Figures 7–8 · Prefill latency

Use the [host setup](../) and [baseline builds](../patches/).
Place the following weights under `MODEL_ROOT`. The local DeepSeek name differs from upstream.

| Model | Local directory |
| --- | --- |
| [Qwen/Qwen2.5-14B](https://huggingface.co/Qwen/Qwen2.5-14B) | `Qwen2.5-14B` |
| [deepseek-ai/DeepSeek-V2-Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite) | `deepseek-V2-Lite-16b` |
| [Qwen/Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) | `Qwen3-30B-A3B` |

Use `ShareGPT_V3_unfiltered_cleaned_split.json` from
[ShareGPT Vicuna](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered).
Choose one model and workload per run.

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

Models are `qwen2.5`, `deepseek` and `qwen3`. Workloads are `sharegpt` and `vllm`.
Keep the same `OUT` across backends. Keep histories private.

`$OUT/7-8/<model>/<workload>/prefill.csv` reports mean prefill latency
(scheduling to first token), its reduction against each baseline and mean
engine TTFT (queue entry to first token). Both times are in ms. The driver
does not generate the Figure 8 bandwidth series.
