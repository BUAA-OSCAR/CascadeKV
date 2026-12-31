# Benchmark KV cache systems

Choose the workload first. Use the same requests, model and hardware when
comparing systems. For measured numbers, see [benchmark results](results.md).

| Goal | Workload | Entry point |
| --- | --- | --- |
| Time one offline batch | 30 distinct prompts, each repeated three times | [vLLM Benchmark](#run-the-offline-benchmark) |
| Measure multi-turn traffic | 4,096 ShareGPT sessions, then a replay of the first 64 | [ShareGPT](#run-sharegpt) |
| Query a saved document collection | Fill once, then query the persistent pool over HTTP | [Long Doc QA](long_doc_qa/README.md) |
| Reproduce the homepage comparison | 90 distinct cached prompts, each with 32,768 input tokens and 16 output tokens | [Llama-3.3-70B TP=8](llama70b_tp8/README.md) |

The first two workloads share [run-vllm.sh](run-vllm.sh),
[benchmark.py](benchmark.py) and [report.py](report.py). Choose
CascadeKV, LMCache Disk or Mooncake SSD with `--system`. For CascadeKV,
select io_uring or SPDK. The other workloads have their own launchers
and support SGLang HiCache FastFile as a comparison system.

## vLLM Benchmark and ShareGPT

Choose a workload and a system. Use the same model template and GPU
placement for each run. CascadeKV can use either a mounted SSD or raw
NVMe. Both baselines use a mounted SSD.

The [offline worker](vllm_benchmark/runner.py) uses the vLLM Python API.
The [ShareGPT client](sharegpt/client.py) streams replies from a local
HTTP server and preserves conversation history for replay.
The offline batch contains 30 synthetic prompts repeated three times in a
fixed shuffle. All 90 arrive together. ShareGPT reports Fill, Replay and
the full run separately. Both use the same [configuration](common/config.py),
[latency metrics](common/metrics.py) and [bandwidth accounting](common/bandwidth.py).

| `--system` | Storage | Host memory |
| --- | --- | --- |
| `cascadekv` (default) | [io_uring](#io_uring) by default, or [SPDK](#spdk) with `--spdk-profile` | 20 GiB × TP by default. Set `io.staging_gib` to override the total. |
| `lmcache` | LMCache Disk with direct I/O requested | 50 GiB per rank |
| `mooncake` | Mooncake Store with SSD offload through LMCacheConnectorV1 | Per rank, 10 GiB for LMCache, 38 GiB for the store and 1 GiB each for client and offload buffers |

Set **`io.capacity_gib`** in the JSON passed to `--config` to choose the
total SSD cache budget for each system. Use the same file for all three
runs. The templates specify 1,024 GiB (1 TiB). Use a positive whole
number of GiB. CascadeKV applies the budget to one pool and rounds down
to complete KV blocks. LMCache Disk and Mooncake SSD split the budget
equally across TP ranks. With 257 GiB and TP=2, each baseline rank gets
128.5 GiB. LMCache uses GiB and Mooncake uses bytes. Check the resolved
settings with `--dry-run` before running the comparison.

All mounted SSD runs require at least the configured total plus 4 GiB of
free space. For SPDK, `store_gib` describes the entire store and leaves
the per-pool budget unchanged.

At TP=4, CascadeKV defaults to 80 GiB of staging and the two baselines
each budget 200 GiB across ranks. To compare at 200 GiB, set
`"staging_gib": 200` in the benchmark's `io` object. CascadeKV counts
shared buffers once and divides the remainder by layout. See the
[host budget](../docs/configuration.md#set-the-host-memory-budget) for
why this does not guarantee 50 GiB of reusable cache per rank.

Model weights stay on the GPU. CascadeKV
restores KV data asynchronously on both backends. LMCache Disk and Mooncake SSD keep
synchronous loading. All three disable asynchronous vLLM scheduling.
The io_uring templates use `read_qd=32`. SPDK benchmarks use `read_qd=4`
per rank, including when the input template specifies another depth.

## Choose a workload

Run from the repository root. A preview needs Bash and Python 3.10+.
It starts no services and opens no devices.

| Model | `--model` | One GPU | Two GPUs |
| --- | --- | --- | --- |
| Qwen2.5-14B | `qwen2.5` | [TP=1](../examples/qwen2.5-14b/benchmark.json) | [TP=2](../examples/qwen2.5-14b/benchmark-tp2.json) |
| DeepSeek-V2-Lite | `deepseek` | [TP=1](../examples/deepseek-v2-lite/benchmark.json) | [TP=2](../examples/deepseek-v2-lite/benchmark-tp2.json) |

```bash
ex=examples/qwen2.5-14b
work=$(mktemp -d "$HOME/ckv-bench-XXXXXX")
cp "$ex/benchmark.json" "$work/input.json"
echo "$work"
bash "$ex/run-vllm.sh" --config "$work/input.json" --workload vllm_benchmark --dry-run
```

Use `benchmark-tp2.json` for two GPUs. DeepSeek also has templates for
[four GPUs](../examples/deepseek-v2-lite/benchmark-tp4.json) and
[eight GPUs](../examples/deepseek-v2-lite/benchmark-tp8.json).
They use consecutive GPU and I/O core IDs starting at 0, the next core
for snapshots and NUMA node 0. Adjust placement to match your host.
Set `io.model_config` to the
absolute path of the model’s `config.json`. Both the runner and the
offline calibrator read this file. To try another supported model,
copy a template and use `bash benchmarks/run-vllm.sh --model /models/llama --config "$work/input.json" --dry-run`.
The directory passed to `--model` overrides the template for that run.
Check GPU and CPU placement with `nvidia-smi topo -m` and `numactl --hardware`.

| Field | One GPU | Two GPUs |
| --- | --- | --- |
| `gpu` or `gpus` | `0` | `[6, 7]` |
| `numa_node` | `1` | `1` |
| `io.cores` | `[48]` | `[48, 49]` |
| `io.snapshot_core` | `49` | `50` |
| `prompt_tokens` for `vllm_benchmark` | 32,768 | 100,000 |

The templates reserve the same CPU IDs for every system. Choose idle
GPUs, one local CPU per rank and a separate CPU for snapshots. Set
`scratch_mount` to a dedicated SSD mount for all file-based runs.
If set, `scratch_subdir` must already exist under that mount.
For a shorter offline test, lower `prompt_tokens` and keep
`engine.max_model_len` at least 16 tokens larger.

## Prepare the environment

Use Linux, `numactl`, NumPy and vLLM 0.18.0. Use the matching build and dependencies for each system. Reuse the same `ex` and `work` paths across
shells. The launcher checks GPU availability and creates a new output
directory. Choose a different output path for each run.

The runner follows the [fast-ae workloads](https://github.com/BUAA-OSCAR/CascadeKV/tree/ce920bf6c36c19eb39c8d65f24dee674f597d961/AE/Figure7-8)
and reads their timing records. Follow the [matching build instructions](https://github.com/BUAA-OSCAR/CascadeKV/tree/ce920bf6c36c19eb39c8d65f24dee674f597d961/AE/patches)
in a separate checkout for the components you use.

- **ShareGPT** needs `aiohttp`, Transformers and the vLLM timing patch
  that logs `[ONLINE_REQUEST_METRICS]`. Use the same vLLM build across systems.
- **LMCache Disk** needs the instrumented LMCache v0.4.3 build for bandwidth.
- **Mooncake SSD** additionally needs the LMCache Mooncake SSD patch,
  Mooncake v0.3.13 with the `uring_file.cpp` timing patch, and
  `mooncake_http_metadata_server` and `mooncake_master` on `PATH`.
  Leave local ports 8005, 50051 and 9003 free. The runner manages both services.

## Run on AMD GPUs

Use a [HIP installation](../docs/hip.md) and add `--rocm` to the CascadeKV
commands for offline vLLM or ShareGPT. Both storage backends are supported.
Use a separate configuration directory for each accelerator's offline measurements.
The launcher selects GPU ordinals through `ROCR_VISIBLE_DEVICES` and checks
the ROCm build in a subprocess. The report compares runs on matching
accelerators and GPU models. Set `engine.attention_backend` in a custom
configuration to override the example defaults.

```bash
bash examples/qwen2.5-14b/run-vllm.sh --rocm --dry-run
bash examples/deepseek-v2-lite/run-vllm.sh --rocm --workload sharegpt --dry-run
```

## Run the offline benchmark

```bash
bash "$ex/run-vllm.sh" --config "$work/input.json" --workload vllm_benchmark --system cascadekv --output "$work/ckv"
bash "$ex/run-vllm.sh" --config "$work/input.json" --workload vllm_benchmark --system lmcache --output "$work/lmc"
bash "$ex/run-vllm.sh" --config "$work/input.json" --workload vllm_benchmark --system mooncake --output "$work/mc"
python3 benchmarks/report.py "$work/ckv" "$work/lmc" "$work/mc" > "$work/offline.csv"
```

All requests generate exactly 16 tokens with greedy decoding.

## Run ShareGPT

Set `SHAREGPT` to the original
[ShareGPT Vicuna](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered)
JSON file. Keep the same private history directory for all systems
using one model. Run them sequentially. Add `--dry-run` to preview.

```bash
export SHAREGPT=/data/ShareGPT_V3_unfiltered_cleaned_split.json
chat=(--config "$work/input.json" --workload sharegpt --history "$work/history")
bash "$ex/run-vllm.sh" "${chat[@]}" --system cascadekv --output "$work/chat-ckv"
bash "$ex/run-vllm.sh" "${chat[@]}" --system lmcache --output "$work/chat-lmc"
bash "$ex/run-vllm.sh" "${chat[@]}" --system mooncake --output "$work/chat-mc"
python3 benchmarks/report.py "$work/chat-ckv" "$work/chat-lmc" "$work/chat-mc" > "$work/chat.csv"
```

The runner checks the dataset hash, starts vLLM on localhost
(`--port 18019`) and selects the longest conversations by total user
characters. Up to 64 sessions run concurrently. Turns within a session
stay in order. Fill sends 17,402 requests. After a 10-second pause,
replay sends 324. The first run records assistant replies for each
phase. Later runs generate fresh completions but use the recorded replies
in subsequent prompts. Use a different history directory for a new model.

## CascadeKV storage

### io_uring

Use the [io_uring build and shell exports](../docs/io_uring.md#1-build-and-install).
File-based runs clean up their temporary cache directories on exit.
Persistent services keep their pools.

### Calibrate before launch

Both vLLM Benchmark and ShareGPT use **1 MiB** chunks capped at one KV
block unless you supply offline measurements. For io_uring, place
`calibration.json` beside `--config` (or the bundled `benchmark.json`).
Use the same GPU and CPU placement as the run.

```bash
CUDA_VISIBLE_DEVICES=0 numactl --physcpubind=48 --membind=1 \
  "$CKV_PREFIX/bin/ckv-calibrate" "$work/input.json" --gpu 0 --rounds 5 > "$work/calibration.json.tmp" &&
  mv "$work/calibration.json.tmp" "$work/calibration.json"
```

When using `--spdk-profile`, only its directory is searched. Use a
separate directory as shown below. For an existing named pool, run the
[SPDK calibrator](../docs/configuration.md#offline-calibration) on its
full service profile and put the result beside `devices.json`.

`--dry-run` reports `chunk_source` and includes any measurements. Real
runs copy them beside the generated `io.json` in the output directory.
The runners never calibrate at startup. LMCache and Mooncake ignore this file.

### SPDK

Use an [already formatted named store](../docs/pool.md#prepare-a-named-spdk-store).
Install [SPDK tools](../docs/spdk.md#1-build-and-install) with `ckv-meta` and
`ckv-pool` in the same directory on `PATH`, or set `CKV_PREFIX` to their
installation prefix. Stop other users of these devices first.

`--spdk-profile` takes only the device settings in `examples/spdk.json`.
Include `devices`, `offset_mib`, `shm_id`, `allow_raw_nvme` and `read_priority`.
Only `store_gib` and `pool_name` are optional additions. Keep model, CPU
and memory settings in the benchmark `--config` file. The
[Long Doc QA runner](long_doc_qa/README.md#spdk) uses a full service profile.

```bash
mkdir -p "$work/spdk"
cp examples/spdk.json "$work/spdk/devices.json"
raw=(--config "$work/input.json" --spdk-profile "$work/spdk/devices.json")
bash "$ex/run-vllm.sh" "${raw[@]}" --dry-run
```

Edit the device file to match the store's PCI addresses in order, offset
and shared memory ID. Omit `store_gib` to use the recorded size, or supply
the exact total. Set `allow_raw_nvme` to `true` only after checking the
dedicated devices. Repeat the preview. It prints settings without opening
devices or checking free space. The runner never formats a store.

By default the pool name is `benchmark-<weights-directory-name>-<workload>`.
For example, Qwen2.5-14B uses `benchmark-Qwen2.5-14B-vllm_benchmark` for the
offline run and `benchmark-Qwen2.5-14B-sharegpt` for ShareGPT. To override
it, set `pool_name` in the device file. Use a separate pool per model and
workload because their cache namespaces differ. Allow space for the KV
budget, blob tails and metadata for each pool.

For a **new** pool only, add `--create-pool`. This runs `ckv-pool create`
before starting the service and fails if the name already exists.

```bash
bash "$ex/run-vllm.sh" "${raw[@]}" --create-pool --output "$work/spdk-first"
```

To reopen the same named pool, omit the flag. The runner records
`create_pool` separately from the recovered block count. A reopened pool
can still be empty. SPDK benchmarks require a named pool.

```bash
bash "$ex/run-vllm.sh" "${raw[@]}" --output "$work/spdk-repeat"
```

## Read the results

Start with `total_time_s` in `summary.json` or the CSV. This is elapsed
time for the entire workload, including queueing and overlapping requests.
Model loading and service startup are excluded. `timing.json`
stores the raw monotonic clock readings in nanoseconds.

For a restore comparison, read SSD and E2E rates alongside the number of
bytes read. These rates cover active transfers. Equal rates can accompany
different completion times if queueing, idle gaps or decoding time differ.
For the separate TP=8 run, follow its [timing definitions](llama70b_tp8/README.md#reference-run)
before comparing prefill across engines.

- **vLLM** times one `generate` call for all 90 requests, from batch
  submission until the full set of outputs returns.
- **ShareGPT** times each phase from the first chat submission through
  the last complete streaming response. The `all` row includes the
  10-second pause and any setup between phases. Use `workload_time_s`
  to compare the two phases combined without that gap.

The report requires `timing.json` and the recorded accelerator and GPU models.
`summary.json` also contains mean engine timings and an input hash.
`requests.json` contains per-request measurements. `bandwidth.json`
reports active transfer rates by phase. The CSV report checks the
model path, engine settings, GPU and CPU placement, loading mode
and exact prompt hashes before combining results. It labels each row
with `async_restore` and reports `read_qd` and `pool_name` when recorded.
Compare synchronous and asynchronous CascadeKV runs separately.

Successful runs record these checks in `run.json`, `summary.json` and the CSV.

- `capacity_gib` is the configured SSD budget across all ranks. The report
  checks it against `benchmark.json` and the generated `io.json` for CascadeKV,
  `lmcache.yaml` for LMCache Disk or `offload.json` for Mooncake SSD.
  Keep these files together with `run.json` for verification.
- `cpu_affinity` lists the CPUs available to the offline worker at startup
  or the ShareGPT server after its health check. Both runners check the
  effective Linux affinity against the `numactl` mask before issuing requests.
  This check covers the main process only.
- `initial_cache_state` describes the KV store before the workload, including
  before ShareGPT populates it. LMCache and Mooncake start `cold` in private
  temporary directories. CascadeKV reads `initial_committed_blocks` from the
  first recovery in `meta.log`. Zero means `cold` and a positive count means
  `populated`. A missing or ambiguous recovery record fails the run.
  A populated pool does not guarantee hits for the current prompts.

The report rejects unequal SSD budgets, inconsistent backend limits,
different CPU lists, different initial block counts and missing placement
or cache records. Check host memory budgets separately.
Even equal block counts cannot establish that two pools contain the same keys.

With one CascadeKV run and verified conditions,
`cascadekv_gain_pct` on each baseline row is the reduction in mean
prefill latency for that phase, `100 × (1 − CascadeKV / baseline)`.
A positive value means CascadeKV is faster.

| Field | Definition |
| --- | --- |
| `total_time_s` | Elapsed seconds from first submission to final completion |
| `workload_time_s` | Sum of measured phase durations, excluding the gap between phases |
| `prefill_ms` | First scheduling to first token |
| `ttft_ms` | Queue entry to first token |
| `tpot_ms` | First to last output token divided by 15, averaged across requests |
| `ssd_gib_s` | SSD bytes read divided by time with an outstanding read |
| `e2e_gib_s` | The same bytes divided by time with a read or associated GPU transfer in flight |

[Bandwidth accounting](common/bandwidth.py) merges overlapping intervals across
ranks, excluding gaps, writes and CPU-only hits. A shared read counts SSD
bytes once and includes the GPU transfer on every participating rank.
A phase without reads has no bandwidth value. Missing instrumentation or incomplete timings
fail validation. Check `engine.log` for offline runs and `server.log` for
ShareGPT. Check `meta.log` for CascadeKV configuration and calibration.
