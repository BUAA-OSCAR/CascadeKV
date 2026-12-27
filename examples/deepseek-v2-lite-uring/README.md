# Run DeepSeek-V2-Lite-16B with io_uring

Use this example to measure how quickly vLLM reuses cached prompt data
from an SSD. It runs 30 prompts three times, generating 16 tokens per
request. The BF16 model stays on the GPU. CascadeKV restores cached data
asynchronously while vLLM can work on other requests.

## Before you start

1. [Build and verify the io_uring backend](../../docs/io_uring.md#build).
   Use the same Bash session from the repository root.
2. Use vLLM 0.18.0 and install `numactl` for CPU and memory binding.
3. Have a local copy of DeepSeek-V2-Lite-16B, including the weights,
   tokenizer and `config.json`.
4. Choose a writable directory on a dedicated SSD mount. The benchmark
   removes its temporary cache on exit. A regular service keeps its cache
   across restarts.

## 1. Choose one or two GPUs

Tensor parallelism (TP) splits the model across GPUs. Each GPU has one
worker, called a rank. The examples use one I/O CPU per rank and one
additional CPU for the metadata service.

| Setting | One GPU | Two GPUs |
| --- | ---: | ---: |
| Template | [benchmark.json](benchmark.json) | [benchmark-tp2.json](benchmark-tp2.json) |
| Input tokens per request | 32,768 | 100,000 |
| Staging budget across all ranks (`io.staging_gib`) | 22 GiB | 50 GiB |
| SSD cache capacity (`io.capacity`, blocks) | 138,084 | 69,042 |
| Size of one 256-token KV block per rank | 7.59 MiB | 7.59 MiB |
| Maximum outstanding I/Os per rank | 32 | 32 |

The launcher reads the model configuration and selects the shared MLA
layout automatically. Both templates store one copy of each block.
The one-GPU template uses about 1 TiB of SSD space and the two-GPU
template uses about 512 GiB. Reduce `io.capacity` to fit a smaller SSD.

At TP=2, the 50 GiB budget includes 43.37 GiB of shared reads,
0.68 GiB of completion flags, 0.95 GiB of shared writes and about
5 GiB of private write space on rank 0. Rank 1 needs no private pool.
Only rank 0 saves KV data. Both ranks alternate SSD reads and copy each
chunk to their own GPU. Leave `io.mla_read_pool_mib` unset for automatic sizing.
See [staging memory](../../docs/io_uring.md#staging-memory) for details.

Before starting, the launcher checks for enough free space to hold the
configured cache plus a 4 GiB safety margin. It does not allocate a
separate 4 GiB file or add those bytes to the cache.

## 2. Copy and edit the template

```bash
ex=examples/deepseek-v2-lite-uring
export CKV_PREFIX="$PWD/build/uring/install"
work=$(mktemp -d "$PWD/build/deepseek-XXXXXX")
profile=benchmark.json  # Use benchmark-tp2.json for two GPUs.
cp "$ex/$profile" "$work/input.json"
echo "$work/input.json"
nvidia-smi topo -m
numactl --hardware
```

Edit the `input.json` file at the printed path.

| Field | Example | Meaning |
| --- | --- | --- |
| `model_root` | `/models` | Parent directory of the model folder. The launcher looks for `deepseek-V2-Lite-16b` under this directory. |
| `scratch_mount` | `/mnt/ssd` | SSD mount point. The launcher rejects `/`. |
| `scratch_subdir` | `my-cache` | Existing writable directory relative to the mount. Omit this field if you can write directly to the mount root. |

At startup each rank checks whether it can copy a batch directly into GPU
pages. If the CUDA runtime reports that batch copies are unsupported, the
rank automatically uses high-priority scatter. To compare
with the scatter kernel, set `"mla_batch_dma": false` inside `io`. Both
paths can read the same pool and use the same writeback logic.

### Choose GPU and CPU IDs

Check GPU usage with `nvidia-smi`. Use the topology output from step 2
to choose available CPUs on the same NUMA node as the GPUs, preferably
near the SSD. The following examples use node 1. Adjust the IDs for
your host.

| JSON field | One GPU | Two GPUs | What it controls |
| --- | --- | --- | --- |
| `gpu` or `gpus` | `"gpu": 0` | `"gpus": [6, 7]` | GPUs that run inference. Use only the field for your template. |
| `numa_node` | `1` | `1` | NUMA node for vLLM CPU and memory placement. |
| `io.cores` | `[48]` | `[48, 49]` | One I/O CPU per GPU, in the same order. |
| `io.snapshot_core` | `49` | `50` | Separate CPU for the metadata service to save the cache index. |

In the two-GPU example, CPU 48 handles I/O for GPU 6 and CPU 49 handles
I/O for GPU 7. CPU 50 handles snapshots. Leave other CPUs on that node
available to vLLM. Edit `cores` and `snapshot_core` inside the `io` object.

Preview the model path, worker settings and block size. This checks
configuration consistency without starting inference or checking free space.

```bash
"$ex/run-vllm.sh" --config "$work/input.json" --dry-run
```

## 3. Choose the chunk size offline

Run the calibration tool once to select the
[chunk size](../../docs/io_uring.md#how-cascadekv-chooses-the-chunk-size)
before the first launch. Reusing the output lets the service skip
measurement at startup. Match these variables to the settings in step 2.
For the two-GPU example, set `gpu=6` and keep `cpu=48` and `node=1`.

```bash
gpu=0    # First GPU in the selected profile
cpu=48   # First I/O CPU in io.cores
node=1   # NUMA node for the probe's host memory
CUDA_VISIBLE_DEVICES="$gpu" numactl --physcpubind="$cpu" --membind="$node" \
  "$CKV_PREFIX/bin/ckv-calibrate" "$work/input.json" --gpu 0 --rounds 5 \
  > "$work/calibrated.json"
```

`CUDA_VISIBLE_DEVICES` exposes only the selected GPU, so the probe uses
`--gpu 0` even when the physical GPU ID is 6. Check for `selected=` and a
successful exit before continuing.

## 4. Run the benchmark

```bash
"$ex/run-vllm.sh" --config "$work/calibrated.json" --output "$work/run-1"
```

Reuse `calibrated.json` for later runs with the same configuration.
Choose a new output directory each time. If you skip step 3, pass
`"$work/input.json"` instead. Each benchmark run then calibrates at
startup because it creates a new temporary pool.

## 5. Read the results

```bash
cat "$work/run-1/summary.json"
cat "$work/run-1/bandwidth.json"
```

Expect 90 completed requests. In `summary.json`, `prefill_ms` measures
time from first scheduling to the first token. `ttft_ms` also includes
time waiting in the queue.

In `bandwidth.json`, `read_bytes` counts each SSD read once, even when
both GPUs consume it. For the same bytes,
`ssd_gib_s` counts time with an SSD read in flight. `e2e_gib_s` also
includes the GPU transfer on the issuing rank. The peer copy is
visible in the optional I/O trace and can finish later. Overlapping
intervals count once. Both rates exclude idle time between restores.

The command in step 4 saves results in `$work/run-1`. Check `meta.log` for
calibration and startup, and `engine.log` for model loading, worker settings
and errors.

## Optional restart recovery test

The benchmark ends at step 5. To check whether a saved prompt can be
reused after a restart, run a separate one-GPU service with a persistent
pool. Use [io.json](io.json) and [connector.json](connector.json) for
DeepSeek-V2-Lite-16B. The benchmark's temporary pool has already been removed.

1. Follow the [service walkthrough](../../docs/io_uring.md#persistent-pools)
   with `ex=examples/deepseek-v2-lite-uring` and the matching model weights.
2. On an empty pool, send the 513-token example request. Wait for
   `CascadeKV snapshot blocks=2`. Stop vLLM first, then `ckv-meta`.
3. Restart both services with the same configuration. Check for
   `CascadeKV recovered 2 committed blocks` when vLLM connects.
4. [Read the external cache hit counter](../../docs/io_uring.md#5-confirm-that-vllm-reused-the-saved-prefix),
   repeat the same request and read the counter again. An increase
   confirms that vLLM reused cached tokens after the restart.
