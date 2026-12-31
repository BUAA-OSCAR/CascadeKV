# Run DeepSeek-V2-Lite with vLLM

Choose a [benchmark template](#1-choose-a-template) for a system
comparison or [test a service restart](#test-cache-reuse-after-a-restart)
with a persistent pool. Run the commands from the repository root.
A workload preview only needs Python 3.10+ and Bash.

## 1. Choose a template

| Template | Offline input tokens per request | Default staging memory | SSD budget |
| --- | ---: | ---: | ---: |
| [One GPU](benchmark.json) | 32,768 | 20 GiB | 1 TiB |
| [Two GPUs](benchmark-tp2.json) | 100,000 | 40 GiB | 1 TiB |
| [Four GPUs](benchmark-tp4.json) | 100,000 | 80 GiB | 1 TiB |
| [Eight GPUs](benchmark-tp8.json) | 100,000 | 160 GiB | 1 TiB |

Staging memory and SSD capacity are totals across the TP group.
The input length applies to the offline workload. ShareGPT uses the
selected conversations.

```bash
ex=examples/deepseek-v2-lite
work=$(mktemp -d "$HOME/ckv-bench-XXXXXX")
cp "$ex/benchmark.json" "$work/input.json"
echo "$work"
```

For two, four or eight GPUs, copy the corresponding TP template. In the copy, set
`io.model_config` to the absolute path of the model’s `config.json`. Check the
[GPU IDs and CPU placement](../../benchmarks/README.md#choose-a-workload).
With TP=2, 4 or 8, check [shared staging memory](../../docs/configuration.md#set-the-host-memory-budget) before starting.

## 2. Preview a workload

```bash
bash "$ex/run-vllm.sh" --config "$work/input.json" --workload vllm_benchmark --dry-run
bash "$ex/run-vllm.sh" --config "$work/input.json" --workload sharegpt --dry-run
```

CascadeKV uses [io_uring](../../benchmarks/README.md#io_uring) by default.
For file-based runs, set `scratch_mount` to a dedicated, mounted SSD.
For [SPDK](../../benchmarks/README.md#spdk), pass a copy of the
[device template](../spdk.json) to `--spdk-profile` with settings for an
already formatted store. The SPDK runner ignores `scratch_mount`.
Use `--create-pool` only for a new named pool. CascadeKV restores
asynchronously with QD 4 on SPDK and QD 32 on the file template. For a baseline,
add `--system lmcache` or `--system mooncake` and use a mounted SSD.

## 3. Run and compare

[Prepare the environment](../../benchmarks/README.md#prepare-the-environment)
for the selected system. The following command runs the offline workload with CascadeKV and io_uring.

```bash
bash "$ex/run-vllm.sh" --config "$work/input.json" --workload vllm_benchmark --output "$work/run-1"
cat "$work/run-1/summary.json"
cat "$work/run-1/bandwidth.json"
```

Expect 90 completed requests. Follow the [offline comparison](../../benchmarks/README.md#run-the-offline-benchmark)
or [ShareGPT replay](../../benchmarks/README.md#run-sharegpt) to run
the other systems and produce one CSV per workload.

The io_uring comparison removes its temporary pool after the run. SPDK
keeps the named pool, so select a fresh one for a cold run. For a saved
document set with separate Fill and Query phases, follow [Long Doc QA](../../benchmarks/long_doc_qa/README.md).

## Test cache reuse after a restart

Use a persistent service and a fresh pool for this test. Follow the
[io_uring](../../docs/io_uring.md#2-configure-the-cache) or
[SPDK](../../docs/spdk.md#2-configure-the-cache) quickstart. Set
`ex=examples/deepseek-v2-lite` and `MODEL` to your DeepSeek-V2-Lite weights.
The [configuration generator](../prepare.py) uses the same templates.
It defaults to one GPU. For TP=2, 4 or 8, pass the same value to
`prepare.py --tp` and vLLM's `--tensor-parallel-size` and select that
many GPUs.

1. Send the 513-token request and wait for `CascadeKV snapshot blocks=2`.
2. Stop vLLM, then `ckv-meta`. Restart both with the same profiles.
   On SPDK, reopen the named pool without rerunning the creation steps.
3. Check for `CascadeKV recovered 2 committed blocks`. Repeat the request
   and verify that `vllm:external_prefix_cache_hits_total` increases.
