# Store the vLLM KV cache on SSD with io_uring

CascadeKV can keep a copy of previously computed prompt data (the KV cache)
in files on a mounted SSD. When a request repeats a prefix that has left GPU
memory, CascadeKV can read it back instead of computing it again. Model
weights stay on the GPU in the examples below.

Start with [Build](#build), then choose one of these paths.

| I want to… | What to run | Free SSD space |
| --- | --- | --- |
| Check that file I/O and recovery work | [Host tests](#verify), no model or GPU needed at runtime | At least 2 GiB |
| Check that a second request can reuse a saved prompt after a restart | [Run a local vLLM service](#persistent-pools), one GPU | A few GiB for cache files |
| Measure latency and restore bandwidth | [Qwen2.5-14B](../examples/qwen2.5-14b-tp1-uring/README.md) or [DeepSeek-V2-Lite-16B](../examples/deepseek-v2-lite-tp1-uring/README.md), one or two GPUs | Set by the benchmark profile. See [storage layout](#storage-layout). |

A **pool** is a directory containing cached data and its index. The
benchmark launcher removes its temporary pool when the run finishes.
A regular service keeps its pool on disk after inference stops.

## Build

If you already have the `io_uring-backend` branch checked out, skip the
clone. Run the remaining commands in Bash from the repository root.

```bash
git clone --branch io_uring-backend https://github.com/BUAA-OSCAR/CascadeKV.git
cd CascadeKV
```

Activate your Python environment. You need Linux with
io_uring enabled, a C++17 compiler, CMake 3.22+, CUDA Toolkit 13, Python
3.10+ with development headers, pybind11, and development packages for
liburing, json-c and zlib. For inference, use vLLM 0.18.0. Install
`numactl` for CPU and memory binding.

The benchmark examples use scripts included in the repository to generate
prompts and report results. For a persistent service, go directly from
[verification](#verify) to [starting vLLM](#persistent-pools).

### Choose the GPU architecture

Run this on the machine that will serve requests.

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
```

Use the GPU's **compute capability** without the decimal point for
`CMAKE_CUDA_ARCHITECTURES`. For example, an A100 reports `8.0`, so use
`80`. A 40 GB and an 80 GB A100 use the same value.

| GPU examples | Compute capability | CMake value |
| --- | --- | --- |
| A100, A30 | 8.0 | `80` |
| A10, A40, RTX A6000 | 8.6 | `86` |
| L4, L40S, GeForce RTX 4090 | 8.9 | `89` |
| H100, H200, GH200 | 9.0 | `90` |
| B200, GB200 | 10.0 | `100` |
| GeForce RTX 5090 | 12.0 | `120` |

For other GPUs, check [NVIDIA's list](https://developer.nvidia.com/cuda/gpus).
These values select a compiler target. The example memory budgets were
tested on A100s. For a build shared by A100 and H100 hosts, use
`-DCMAKE_CUDA_ARCHITECTURES="80;90"` as described in the
[CMake reference](https://cmake.org/cmake/help/latest/prop_tgt/CUDA_ARCHITECTURES.html).

### Compile and install

Replace `80` below if needed. Use a separate build directory and leave
the NVMe driver and filesystem mount in place. Building and running the
file backend requires no root access or reserved huge pages.

```bash
b="$PWD/build/uring"
cmake -S . -B "$b" -DCKV_STORAGE_BACKEND=io_uring \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release \
  -DCASCADEKV_VLLM=ON -DBUILD_TESTING=ON
cmake --build "$b" -j4
cmake --install "$b" --prefix "$b/install"
cp cascadekv-connector/cascadekv/*.py "$b/install/cascadekv/"
```

If liburing is installed outside the system search paths, pass
`-DURING_INCLUDE=/path/to/include` and `-DURING_LIBRARY=/path/to/liburing.so`
to the CMake configure command.

### Set up your shell

Run these exports from the repository root in each terminal that runs CascadeKV.

```bash
b="$PWD/build/uring"
export CKV_PREFIX="$b/install"
export PYTHONPATH="$CKV_PREFIX${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CKV_PREFIX/cascadekv${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONHASHSEED=0
```

## Verify

Choose an existing writable directory on the SSD. Replace the example
path below. Check that the reported device and free space match your
intended mount before running the tests.

```bash
export TMPDIR=/mnt/ssd/my-scratch
findmnt -T "$TMPDIR"
df -h "$TMPDIR"
ctest --test-dir "$b" --output-on-failure
```

Look for `100% tests passed`. The tests create temporary directories,
exercise direct reads and writes, and check recovery after an interrupted
service and a damaged index. They use host memory in place of a GPU.

With an idle GPU you can also test real transfers. The second command
requires local Qwen2.5-14B weights and the CPU IDs in the sample
[io.json](../examples/qwen2.5-14b-tp1-uring/io.json). It checks that a
repeated prompt restores 512 tokens from storage and generates the same token.

```bash
python3 tests/uring_worker.py "$b/ckv-meta" "$b/uring_gpu_test" auto
python3 tests/uring_vllm.py /path/to/Qwen2.5-14B "$b/ckv-meta" "$TMPDIR"
```

## Persistent pools

Use this example when you want a local vLLM server to remember a shared
prompt across restarts. For example, two conversations might begin with
the same long system prompt. The first request saves the computed KV
blocks on SSD. After the server restarts, the next request can load
matching blocks and skip recomputing that part of the prompt.

The steps below exercise this with one GPU and a 513-token prompt.
The first 512 tokens fill two cache blocks. You will stop both processes,
start them again and verify a cache hit. If you only want latency and
bandwidth measurements, use the model benchmarks at the top of this page.

Run one metadata service (`ckv-meta`) per pool. It tracks which prefixes
are cached. The vLLM worker moves the data between the SSD and GPU.

### 1. Prepare two configuration files

In terminal 1, copy the small Qwen profile. For DeepSeek, change `ex` to
`examples/deepseek-v2-lite-tp1-uring` before copying. Save the printed
configuration directory for terminal 2 and future restarts.

```bash
ex=examples/qwen2.5-14b-tp1-uring
conf=$(mktemp -d "$b/service-XXXXXX")
cp "$ex/io.json" "$ex/connector.json" "$conf/"
echo "$conf"
```

Edit the copies. Keep the configuration and socket outside the pool.

| File | What to set |
| --- | --- |
| `io.json` | Set `storage_path` to an absolute path for a new empty pool on the SSD. Its parent must exist. Choose one available CPU ID in `cores` and a different CPU for `snapshot_core`. |
| `connector.json` | Under `kv_connector_extra_config`, set `io_config` to the absolute path of `io.calibrated.json` in the printed directory and `metadata_socket` to the absolute path of `metadata.sock` there. |

Write out the actual paths in JSON. Shell variables such as `$conf` will
not expand there. Keep `capacity` identical in both files. The supplied
profiles already set the correct block size for their model.

### 2. Calibrate once and start the service

Calibration chooses how much data to transfer in each read. Use the same
SSD, GPU and CPU placement as the worker. The example uses GPU 0, CPU 48
and NUMA node 1. Check them with `nvidia-smi topo -m` and
`numactl --hardware` and substitute your own values. Keep the SSD and GPU
idle during calibration.

```bash
export CUDA_VISIBLE_DEVICES=0
numactl --physcpubind=48 --membind=1 \
  "$CKV_PREFIX/bin/ckv-calibrate" "$conf/io.json" --gpu 0 \
  > "$conf/io.calibrated.json" &&
  "$CKV_PREFIX/bin/ckv-meta" "$conf/io.calibrated.json" "$conf/metadata.sock"
```

Wait for `CascadeKV metadata ready` and leave the service running.
If you skip offline calibration, use the original `io.json` in both the
service command and the connector. A new pool calibrates once at startup
and saves the result for subsequent restarts.

### 3. Start vLLM and check the connection

In terminal 2, activate the same environment and repeat the
[shell exports](#set-up-your-shell). Set `conf` to the directory printed in step 1 and
`MODEL` to the matching local weights. Use the same visible GPU.

```bash
conf=/absolute/path/to/service-XXXXXX
MODEL=/path/to/Qwen2.5-14B
CUDA_VISIBLE_DEVICES=0 vllm serve "$MODEL" --served-model-name cached-model \
  --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 --dtype bfloat16 \
  --max-model-len 4096 --block-size 16 --enable-prefix-caching \
  --no-async-scheduling --enforce-eager \
  --kv-transfer-config "$(cat "$conf/connector.json")"
```

On the first connection to a fresh pool, expect `recovered 0 committed
blocks` in terminal 1. In terminal 3, check the endpoint and submit a
prompt long enough to cache two complete blocks.

```bash
curl -fsS http://127.0.0.1:8000/health
python3 - <<'PY' | curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' --data-binary @-
import json
print(json.dumps({"model": "cached-model", "prompt": [42] * 512 + [43], "max_tokens": 1}))
PY
```

A response with `choices` confirms that inference works. To check that
the SSD cache survives a restart, continue with the same prompt.

### 4. Stop and reopen the pool

1. On a new pool with only the request above, wait for
   `CascadeKV snapshot blocks=2` in terminal 1.
2. Stop vLLM in terminal 2 and wait for the workers to exit. Then stop
   `ckv-meta` with Ctrl+C in terminal 1 and wait for it to exit.
3. In terminal 1, run the command below with the same `conf`. If you
   chose automatic calibration, use `io.json` again.

```bash
"$CKV_PREFIX/bin/ckv-meta" "$conf/io.calibrated.json" "$conf/metadata.sock"
```

After the ready message, restart vLLM with the command from step 3.
When the first client connects, look for `CascadeKV recovered 2 committed
blocks` in terminal 1. This confirms that the index was restored.

### 5. Confirm that vLLM reused the saved prefix

In terminal 3, read the external cache hit counter. Send the same
513-token request from step 3, then read the counter again without
restarting vLLM.

```bash
curl -fsS http://127.0.0.1:8000/metrics | grep '^vllm:external_prefix_cache_hits_total'
```

An increase shows that vLLM reused externally cached tokens. A faster
reply by itself is inconclusive because repeated requests can also hit
GPU memory. For a test that checks SSD reads directly, run the
[Qwen smoke test](#verify).

## Offline calibration (recommended)

Run calibration once before the first launch to keep measurement time
out of startup. The [service example](#2-calibrate-once-and-start-the-service) uses a standalone `io.json`.
For a benchmark, run the same tool on the **whole benchmark JSON** and
pass the resulting file to `run-vllm.sh --config`. The model guides show
the commands. Save the output under a new name and check the exit status.
Redirecting output over the input would erase the configuration.

The probe uses a temporary 256 MiB file and up to 256 MiB of pinned host
memory. It fills in `chunk_sizing` for you. The benchmark stores these
settings under `io.chunk_sizing`. Diagnostics go to stderr and the
updated JSON goes to stdout. Reuse the file across runs. If the disks,
CPU or GPU placement, or queue depth change, repeat calibration. Check the [pool format](#changing-chunk-size-or-tp)
before changing a running configuration.

## Configuration reference

### How CascadeKV chooses the chunk size

A **KV block** holds 256 tokens for one GPU worker. Its size depends on
the model, KV data type and how the model is split across GPUs. Keep
`block_bytes` from the matching template.

A **chunk** is the part of a block transferred in one I/O. Smaller chunks
let the GPU start copying earlier while the SSD reads the rest of the
block. Larger chunks reduce the number of operations the CPU must manage.
CascadeKV balances these costs automatically.

Run [offline calibration](#offline-calibration-recommended) once or let
the service measure at first startup.
The tool measures SSD-to-host bandwidth, host-to-GPU bandwidth and the
CPU time spent managing one transfer. It estimates the chunk size in
bytes using

$$
D_* = \sqrt{D_{\mathrm{block}} \, T_{\mathrm{ctrl}} \, \max(B_{\mathrm{SSD}}, B_{\mathrm{H2D}})}
$$

Here $D_{\mathrm{block}}$ is the block size in bytes, $T_{\mathrm{ctrl}}$
is the CPU overhead per chunk in seconds, and both bandwidths are in
bytes per second. The tool uses aggregate SSD bandwidth for an array.
Starting at the smallest eligible size, CascadeKV doubles the transfer
size until it reaches the estimate. If the estimate falls between two
sizes, it rounds up. If no size reaches the estimate, it uses the largest
eligible size. A transfer never exceeds one KV block.

Check `selected=` in the calibration output or `chunk=` in the worker
log. For example, `chunk=1048576` means 1 MiB. The final read transfers
only the bytes left in the block.

One additional constraint keeps the choice within the SSD's fast range.
By default, the probe considers consecutive sizes around the peak that
reach at least 95% of the best measured mean read bandwidth.

For the derivation, see Section 5.2 of the
[CascadeKV paper at FAST '27](https://www.usenix.org/conference/fast27/presentation/yang-xinchen).
The [shared sizing code](../cascadekv-core/include/ckv/chunk_sizing.h)
also accounts for the upper end of the measured range.

### Storage layout

Use a mounted filesystem that supports 4 KiB-aligned direct I/O,
preallocation and directory sync. We tested ext4, XFS, F2FS and Btrfs.
Calibration supports a single SSD or an equal-size Linux MD RAID0.

CascadeKV stores the cache in files of about 1 GiB each. Set `capacity`
to the number of KV blocks to store per rank. In a benchmark profile,
adjust `io.capacity` to fit your SSD. The launcher checks for
`capacity × block_bytes × ranks` bytes of cache space (omit the rank
factor for `deepseek-v2-lite-v3`) plus a
4 GiB safety margin. The check does not allocate the extra 4 GiB.

### Staging memory

Set `staging_gib` in `io.json` (or `io.staging_gib` in the benchmark)
once for the whole instance. This limit includes private host buffers,
shared writes, shared reads, their completion flags and the 4 KiB pool
identifier. Shared memory counts once even when both workers map it.
Leave room for vLLM, the index and other process memory separately.

The two-GPU examples use a 50 GiB limit. Sizes below are in GiB, rounded
after allocating whole KV blocks. Totals include the pool identifier.

| Model | Rank 0 private | Rank 1 private | Shared reads | Shared writes | Read flags | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-14B, same TP | 24.49 | 24.49 | 0 | 0.98 | 0 | 49.97 |
| DeepSeek-V2-Lite, MLA v3 | 5.00 | 0 | 43.37 | 0.95 | 0.68 | 49.99 |

- The shared write pool holds up to 128 blocks or 1 GiB. Small budgets
  limit it to half the space left after the pool identifier.
- Qwen workers save their own KV heads. At the same TP they split the
  remaining memory evenly. A single worker gets the whole remainder.
- With two-GPU MLA, rank 0 reserves 10% of the total for writes when
  shared write slots are busy. Rank 1 uses only shared buffers. The rest
  fits as many shared read slots and flags as the cache capacity allows,
  up to 65,536 slots. Both workers can also restore a cached write slot.

Ensure `/dev/shm` can hold the shared portions. In older profiles with
`staging_gib` only in `kv_connector_extra_config` or at the top level of
a benchmark, each writer still gets the specified private allocation
and shared pools are extra. To enforce a total limit, move the setting
into the I/O profile and remove the old field.

### I/O scheduling

The following fields go in `io.json`, or inside `io` in a benchmark file.
Start with the example values.

| Field | How to use it |
| --- | --- |
| `read_qd` | Maximum outstanding data operations per worker, shared by reads and writes. Default 32, range 1–128. Two workers have separate limits. The kernel can split an operation before it reaches the drive. |
| `read_priority` | Set to `true` to prioritize reads in software while allowing queued writes to progress. No hardware priority support is required. |
| `mla_batch_dma` | Defaults to `true`. Each rank tests a small batch copy at startup. If supported, ready MLA chunks go directly from pinned host memory to GPU cache pages. Otherwise CascadeKV uses high-priority scatter by default. Set `false` to force scatter. The CUDA build requires Toolkit 13.0 or newer. |
| `mla_restore_high_priority` | Defaults to `true`. Requests high priority for the two MLA restore streams. This can reduce scheduling delays for the scatter kernel. It does not guarantee higher DMA bandwidth. |
| `snapshot_interval_ms` | How often the metadata service checks for changes to save. The examples use 5000 ms. |

### What survives a restart?

The SSD files hold the cached KV data. A **checkpoint** saves the index
that tells CascadeKV which file locations belong to each prompt prefix.
After a restart, only entries in a valid checkpoint can be reused.

- **Normal shutdown.** Stop vLLM first, then stop `ckv-meta` gracefully.
  Keep the entire pool directory, including any calibration files. Reopen
  the same pool with the same profile, model, namespace and hash seed.
- **Unexpected shutdown.** The service checks `metadata/snapshot_A.dat`
  and `metadata/snapshot_B.dat` and loads the newest valid index. Changes
  since the last completed checkpoint may be lost. The two files protect
  the index during updates. They contain no backup of the KV data.
- **Different weights.** Use a separate pool and namespace. Keep the
  model path, revision, hash seed, page size and cache dtype stable when
  reopening a pool. Keep the prefill token limit fixed for MLA.

See [the restart check](#4-stop-and-reopen-the-pool) to verify recovery.

### Changing chunk size or TP

Choose `storage_layout` in `io.json` **before creating a pool**. The
default keeps existing pools compatible. To try a different format, use
an empty directory and warm the cache again. Changing the setting alone
cannot convert previously saved data.

| `storage_layout` | Can change chunk size on restart | Can change TP on restart | `block_bytes` per rank |
| --- | --- | --- | --- |
| Omitted (default) | Yes | No | As in the original profile |
| `native-v3` | Yes | No | As in the original profile |
| `qwen2.5-14b-page-v4` | Yes | 1, 2, 4 or 8 | 50331648, 25165824, 12582912 or 6291456 respectively |
| `qwen2.5-14b-v3` | Yes | 1 or 2 | 50331648 at TP=1, 25165824 at TP=2 |
| `deepseek-v2-lite-v3` | Yes | 1 or 2 | 7962624 at both settings |

The default reads earlier v2 checkpoints when the model, path, rank count,
capacity and block size match. Its next checkpoint uses the upstream v3
identifier, so older binaries may no longer open the pool. To change only
the chunk size, supply new measurements and keep the same layout.

The model-specific formats are experimental. Use CUDA, BF16 weights
and KV data, and `stage: full`. All explicitly selected layouts keep a `layout.v3` marker alongside the
data and snapshots. Leave it in place.

1. Stop all vLLM processes, then stop `ckv-meta`. Keep `capacity`, the
   model settings, hash seed, namespace and pool path unchanged.
2. For a TP change, update `ranks`, `cores`, `block_bytes` and the vLLM
   TP setting together. Use one I/O core per rank. Keep the snapshot
   core separate. Never run two TP configurations on the same live pool.
3. Recalibrate with the updated profile or omit `chunk_sizing` to use
   automatic calibration. v3 and v4 prefer explicit measurements, then saved
   measurements for the same TP, worker block size, probe CPU and queue
   depth. Repeat offline calibration if the GPU or storage hardware changes.
4. Start the metadata service and vLLM with the updated profile and
   repeat the restart check above. Compare generated tokens with a cold
   run on the target TP before relying on cross-TP reuse. BF16 results
   can differ across parallelism settings.

For a new Qwen2.5-14B pool, set `storage_layout` to
`qwen2.5-14b-page-v4` to keep the GPU's page order. Set `block_bytes`
to 50331648 divided by the current TP. Every 256-token block occupies
48 MiB. The snapshot records the writer TP for each block, so the same
pool can contain blocks saved with different TP values.

- With the same TP, the worker copies pages directly into the GPU cache.
- When TP decreases, each worker reads adjacent source shards and merges
  their rows with CUDA 2D copies.
- When TP increases, workers share a pinned host window and copy only
  their own heads from each row. Each SSD range is read once per live
  window. With an instance limit, the service reserves room for recovered
  blocks that need splitting, up to half the space left after shared writes.
  Each concurrent split uses about 48 MiB in `/dev/shm`. A lookup can join
  an existing split. If a new window cannot fit, vLLM recomputes the suffix.
  The last reader releases the window after GPU completion.

Keep existing `qwen2.5-14b-v3` pools on their original setting.
This format stores each 48 MiB block in global KV head order. At TP=2 each
worker transfers four consecutive heads. The CUDA conversion uses two
additional scratch buffers per GPU, each the size of one local block.

With `deepseek-v2-lite-v3` at TP=2, only rank 0 copies KV data back to
the host and writes it to disk. Both GPUs restore this copy, so use
this layout only when they hold the same MLA data. Existing v3 pools keep their on-disk layout.

On restore, ranks alternate chunks and switch the starting rank on
adjacent disk blocks. Each chunk is read once into shared host memory.
Both ranks can copy it to their GPUs as soon as it is ready. Waiting for
a peer uses no SSD queue credit. After 100 ms a peer may take over an
unstarted read. The slot is reusable after both GPU copies finish.

These settings apply to two-GPU MLA.

- Leave `mla_read_pool_mib` unset for automatic sizing. To choose a
  shared read payload size, specify it in MiB. Rank 0 gets the space left
  after shared writes, reads and flags. Allow at least one private block.
  If no new read slot fits, vLLM can reuse the available prefix and
  recompute the rest. Without an instance budget, the default is 10240 MiB
  with temporary windows for overflow. Only that configuration accepts
  zero for fully dynamic reads.
- Remove `mla_balanced_reads` from older profiles. Alternating reads are
  always enabled. An explicit `true` is accepted for compatibility.
