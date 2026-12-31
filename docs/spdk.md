# CascadeKV with SPDK

Choose SPDK for dedicated NVMe SSDs that CascadeKV can own exclusively.
To keep an existing filesystem mounted, use [io_uring](io_uring.md#quickstart).
The quickstart uses NVIDIA CUDA. For other accelerators, start with
[HIP setup](hip.md) or [Ascend setup](ascend.md).

[Quickstart](#quickstart) · [Configuration](#configuration) · [Offline calibration](configuration.md#offline-calibration) · [Benchmarks](#benchmarks) · [Verify](#verify) · [Recovery](#recovery-and-kv-layouts) · [Migration](#move-a-kv-cache-pool)

## Quickstart

Run **Qwen2.5-14B on one GPU** with vLLM 0.18.0 and the CascadeKV
metadata service (`ckv-meta`). Send a 513-token prompt, restart both
services and repeat the request to verify that vLLM reuses the prefix.

You need local BF16 weights and enough GPU memory for the model and a
4,096-token context. The commands use GPU 0. Run them from the repository
root in Bash, using the same Python environment in each terminal.

### 1. Build and install

Use Linux, Python 3.10+ with development headers, a C++17 compiler,
CMake 3.22+, CUDA Toolkit 13, pkg-config and curl. Install the json-c
development package and the [SPDK build dependencies](https://spdk.io/doc/getting_started.html).

If you already have the repository, skip the clone and change to its root.

```bash
git clone https://github.com/BUAA-OSCAR/CascadeKV.git
cd CascadeKV
```

Build the SPDK submodule from the repository root.

```bash
git submodule update --init --recursive
(cd spdk && ./configure --with-shared && make -j8)
```

#### Set up your shell

Run these exports in both service terminals.

```bash
export SPDK_ROOT="$PWD/spdk"
export LD_LIBRARY_PATH="$SPDK_ROOT/build/lib:$SPDK_ROOT/dpdk/build/lib:$SPDK_ROOT/isa-l/.libs:$SPDK_ROOT/isa-l-crypto/.libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Install the connector once in the active environment. For a specific
target GPU, see [CUDA architecture](configuration.md#choose-the-gpu-architecture).

```bash
python -m pip install '.[vllm]'
command -v ckv-meta ckv-mkfs ckv-fsck ckv-pool ckv-pool-spdk
```

### 2. Configure the cache

> [!WARNING]
> **Formatting a Blobstore can erase existing data.** Before binding any
> device, verify its PCI address, [check ownership and member records](pool.md#device-ownership-and-member-records)
> and stop all users. Use only dedicated NVMe namespaces. Unmounting a
> filesystem or stopping a RAID array does not make its data disposable.
> If the store already exists, skip formatting and open the named pool.

**Terminal 1.** Follow the [SPDK setup guide](https://spdk.io/doc/system_configuration.html)
to reserve huge pages and grant your account access to the selected SSD.
Use the same account for both services.

Generate the service configuration from the model template.

```bash
ex=examples/qwen2.5-14b
MODEL=/path/to/Qwen2.5-14B
conf=$(mktemp -d "$HOME/ckv-XXXXXX")
python3 examples/prepare.py "$ex" --model-dir "$MODEL" --spdk --output "$conf"
```

Keep the printed directory for terminal 2 and future restarts. The
generator writes `io.json` and `connector.json` with matching absolute
paths and leaves raw access disabled.

#### Select the SSD and CPU cores

Edit the generated `io.json`.

| Setting | What to set |
| --- | --- |
| `devices` | Replace `YOUR_NVME_BDF` with the verified PCI address of your SSD, for example `0000:5e:00.0`. |
| `cores`, `snapshot_core` | Choose two available CPU IDs. Use one for I/O and the other for snapshots. |
| `offset_mib` | Start of striped data on each SSD. The template uses 1,024 MiB. Zero maps to 1 MiB. Member records still occupy space at **both ends** of each namespace. |
| `store_gib` | Optional total across all members, including store metadata. Omit to size a new store automatically or reopen an existing store at its recorded size. |
| `pool_name` | Required for a model pool. The generator uses the model example directory name. |
| `capacity_gib` | The model pool reserves 1 TiB of KV data by default. Allow extra space for metadata and partially filled blobs. |
| `allow_raw_nvme` | Set to `true` only after verifying exclusive access to every device. First use also requires permission to write the first and last MiB of each namespace. |

The one-GPU profile uses **20 GiB of staging memory**. Reserve enough
2 MiB huge pages for the budget and SPDK overhead. For a smaller test
on a new pool, set `capacity_gib` to `48` and `staging_gib` to `1`
before creating it.

### 3. Start the services for the first time

**Terminal 1.** A store covers a range on one or more SSDs. Each model
uses a named pool inside that store. Choose the step that matches your devices.

| Starting point | Next step |
| --- | --- |
| New, dedicated devices with no registered stores | Follow the first-use commands below. |
| Another disjoint range on registered devices | [Create an additional store](pool.md#format-a-store) without `--init-device`. |
| Existing store | Skip formatting. List its pools below and create only a missing pool. |
| Unknown ownership or damaged records | Stop. Check [device ownership](pool.md#device-ownership-and-member-records) or [member recovery](pool.md#check-and-repair-member-records). |

**First use only.** This preview takes exclusive access and checks the
devices without writing to them.
The default checks inspect selected locations. For an additional scan of unregistered
space, add `--check-zero` to **both** commands.

```bash
ckv-mkfs --config "$conf/io.json" --init-device --dry-run
```

Confirm the member count, offset and total size in the output. Only after a
successful preview, initialize the devices once.

```bash
ckv-mkfs --config "$conf/io.json" --init-device
```

Both `ckv-meta` and `ckv-calibrate` require an existing named pool.

**New or existing store.** Check membership and list the pools.

```bash
ckv-fsck --config "$conf/io.json" --check-members
ckv-pool list --config "$conf/io.json"
```

Run this command once only if the chosen `pool_name` is absent.

```bash
ckv-pool create --config "$conf/io.json"
```

**Every start.** `ckv-meta` opens the named pool. It requires an
existing store and pool. Leave it running while vLLM uses the pool.

```bash
ckv-meta "$conf/io.json" "$conf/metadata.sock"
```

**Terminal 2.** Wait for `CascadeKV metadata ready`. Repeat the
[shell exports](#set-up-your-shell) and set `conf` to the directory printed
in step 2 and `MODEL` to the same local weights directory.

```bash
conf=/absolute/path/to/ckv-XXXXXX
export PYTHONHASHSEED=0 VLLM_NO_USAGE_STATS=1
MODEL=/path/to/Qwen2.5-14B
CUDA_VISIBLE_DEVICES=0 vllm serve "$MODEL" --served-model-name qwen \
  --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 1 --dtype bfloat16 \
  --max-model-len 4096 --block-size 16 \
  --enable-prefix-caching --no-async-scheduling --enforce-eager \
  --kv-transfer-config "$(cat "$conf/connector.json")"
```

### 4. Send a request

**Terminal 3.** Once vLLM is ready, send the test prompt.

```bash
curl -fsS http://127.0.0.1:8000/health
python3 - <<'PYREQ' | curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' --data-binary @-
import json
print(json.dumps({"model": "qwen", "prompt": [42] * 512 + [43], "max_tokens": 1}))
PYREQ
```

A response containing `choices` confirms inference. The first 512 tokens
fill two cache blocks. On a fresh pool with only this request, wait for
`CascadeKV snapshot blocks=2` in terminal 1 before restarting.

### 5. Restart and check the cache hit

Stop vLLM in terminal 2 and wait for its worker to exit. Then stop
`ckv-meta` in terminal 1 with Ctrl+C and wait for it to exit. Reopen
the same pool in terminal 1. Skip both `ckv-mkfs` and `ckv-pool create`.

```bash
ckv-meta "$conf/io.json" "$conf/metadata.sock"
```

Keep the adjacent `metadata.sock.lock` file. For crash recovery or a
busy path, see [Restart the metadata socket](configuration.md#restart-the-metadata-socket).

Wait for `CascadeKV metadata ready`, then restart vLLM in terminal 2
with the same command and environment from [step 3](#3-start-the-services-for-the-first-time).
Look for `CascadeKV recovered 2 committed blocks` in terminal 1.

In terminal 3, read the counter below, repeat the [request from step 4](#4-send-a-request)
and read the counter again. An increase confirms a cache hit after the
restart.

```bash
curl -fsS http://127.0.0.1:8000/metrics | grep '^vllm:external_prefix_cache_hits_total'
```

## Configuration

Use the [shared settings](configuration.md#storage-settings) to size
the cache, [choose a model](configuration.md#choose-a-model),
place workers and [configure I/O scheduling](configuration.md#schedule-io).
Both backends use [the same transfer sizing rules](configuration.md#offline-calibration).

### Storage layout

The quickstart uses one [Blobstore](pool.md#prepare-a-named-spdk-store).
To add another model, reuse the store settings and create a different
`pool_name` with `ckv-pool create`. Start one pool at a time.

Use `capacity_gib` for each pool. The optional `store_gib` limits the
whole store at format time. Check [available space](pool.md#create-a-pool-for-each-model)
before adding a pool. Keep model profiles in separate directories if
they use different calibration results.

### Staging memory

Reserve enough 2 MiB huge pages for the [host memory budget](configuration.md#set-the-host-memory-budget)
and extra space for SPDK itself. Check available pages on the NUMA node
that runs the workers.

## Benchmarks

Run [vLLM or ShareGPT](../benchmarks/README.md#spdk) for Qwen2.5-14B or
DeepSeek-V2-Lite. The same runner supports LMCache Disk and Mooncake SSD.
CascadeKV uses asynchronous restores and a read queue depth of 4 per
rank. The benchmark opens or explicitly creates a named pool in an
already formatted store and keeps the pool after the run. Give each
model and workload its own pool.
For a separate Fill and Query workflow, see [Long Doc QA](../benchmarks/long_doc_qa/README.md#spdk).

## Verify

For the full host suite and cross-backend pool checks, see the
[test guide](../tests/README.md).

For a live service, use the [restart check](#5-restart-and-check-the-cache-hit).
To check Blobstore, snapshots and metadata with simulated storage,
use the [build environment](#1-build-and-install) from step 1 and run
these commands from the repository root. No SSD binding is needed.

```bash
cmake -S . -B build/spdk-tests -DCKV_STORAGE_BACKEND=spdk -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/spdk-tests --parallel
ctest --test-dir build/spdk-tests --output-on-failure -R '^(blobstore|snapshot|metadata)$'
```

With one idle GPU, run the following check for the Qwen page copies
and both MLA restore paths. It simulates each TP rank on the same GPU
and uses host memory for the source data.

```bash
build/spdk-tests/spdk_portable_gpu_test
```

For an end-to-end write and read on real storage, see the
[manual NVMe check](../tests/README.md#manual-nvme-check). It requires a
disposable pool and runs separately from CTest.

## Recovery and KV layouts

### What survives a restart?

SPDK keeps the [prefix index](configuration.md#save-the-prefix-index)
in the same NVMe pool as the KV data. It writes a new index before
updating the snapshot headers. On restart, `ckv-meta` selects the newest
valid header and checks the index it references.

Keep the original device order, offset, capacity and
[model settings](configuration.md#connect-vllm-to-cascadekv). Follow
[step 5](#5-restart-and-check-the-cache-hit) to reopen the pool without creating it again.

### Move a KV cache pool

To copy a named pool into a mounted directory, follow
[Export SPDK to files](pool.md#export-spdk-to-files). To restore from a
file pool, follow [Import files into SPDK](pool.md#import-files-into-spdk).

### Supported KV layouts

With [model detection](configuration.md#choose-a-model), SPDK stores
all shards of each GQA, MQA or MHA block in a single Blobstore blob and records
the physical shard count in the snapshot. For MLA, it stores one copy of the
compressed KV and RoPE data.

### Shared reads

See [how workers share reads](configuration.md#how-workers-share-reads)
and [MLA transfer settings](configuration.md#control-mla-transfers).
When shared slots are busy, replicas can read their shard independently.
Splitting a wider stored shard always requires a shared slot.
