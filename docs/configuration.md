# CascadeKV configuration

Start with the [io_uring quickstart](io_uring.md#quickstart) or the
[SPDK quickstart](spdk.md#quickstart). Both use two configuration files and an optional file of offline measurements.

For SGLang, use [the linker configuration](sglang.md#start-a-server)
in place of `connector.json`.

| File | Used by | What to configure |
| --- | --- | --- |
| [`io.json`](#storage-settings) | `ckv-meta` and the workers | SSD capacity, host memory, CPU placement and snapshots |
| [`calibration.json`](#offline-calibration) | `ckv-meta` and the workers | Optional measurements for chunk sizing, beside `io.json` |
| [`connector.json`](#connect-vllm-to-cascadekv) | vLLM via `--kv-transfer-config` | Connection to CascadeKV and how to restore prefixes |

## What to set first

| Decision | Set this in the service profile |
| --- | --- |
| Where to store KV data | [io_uring](io_uring.md#storage-layout) uses `storage_path`. [SPDK](spdk.md#storage-layout) uses the device set, store range and `pool_name`. |
| How much SSD space to reserve | Set [`capacity_gib`](#size-the-cache) for the whole pool. The example profiles use 1 TiB. |
| How many workers to run | Match `ranks` to TP. Give each worker one I/O core and reserve a separate [`snapshot_core`](#assign-gpus-and-cpus). |
| How much host memory to use | Omit [`staging_gib`](#set-the-host-memory-budget) for 20 GiB × TP, or set a fixed total in GiB. |
| How to size transfers | Start with the default of up to 1 MiB per I/O. [Calibrate offline](#offline-calibration) to tune it. |

For an existing pool, check [cache reuse](cache_reuse.md) before changing
the model, TP size or storage location.

## Choose the GPU architecture

For AMD, follow the [HIP guide](hip.md) and set `CASCADEKV_HIP=ON`
with `CMAKE_HIP_ARCHITECTURES=gfx90a` for MI210. The commands below
select NVIDIA architectures.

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

Both backends use CMake. To target an A100 with the io_uring build,
pass `-DCMAKE_CUDA_ARCHITECTURES=80` to CMake. For the SPDK build, use
`CUDAARCHS=80 python -m pip install '.[vllm]'`. For other GPUs, use
the corresponding value from [NVIDIA's list](https://developer.nvidia.com/cuda/gpus).

## Storage settings

Edit `io.json` for a service. For CascadeKV benchmarks, edit the
`io` object in the benchmark JSON.

On SPDK, `store_gib` limits the entire store. If omitted when formatting,
CascadeKV uses the available range across the selected devices, subject
to offsets, member records and alignment. Each `pool_name` has its own
KV budget inside that [store](pool.md#prepare-a-named-spdk-store).

### Size the cache

The service, offline vLLM and ShareGPT templates use the budgets below.
Both values cover the entire tensor parallelism (TP) group. The separate
[Long Doc QA runner](../benchmarks/long_doc_qa/README.md#fill-once-and-reuse-the-pool)
defaults to a 512 GiB file pool unless you supply a service profile.

| Setting | One GPU (TP=1) | Two GPUs (TP=2) |
| --- | ---: | ---: |
| `capacity_gib` | 1,024 GiB (1 TiB) | 1,024 GiB (1 TiB) |
| Staging memory (default) | 20 GiB | 40 GiB |

Set `capacity_gib` to the space available for KV data in whole GiB.
Leave additional space for metadata. CascadeKV rounds down to complete
blocks. A 1 TiB pool fits 21,845 Qwen2.5-14B BF16 blocks at either TP
size.

For [vLLM Benchmark and ShareGPT](../benchmarks/README.md#vllm-benchmark-and-sharegpt),
set `io.capacity_gib` in the benchmark JSON for all three systems.
LMCache Disk and Mooncake SSD divide that total equally across TP ranks.
Mounted SSD runs require an additional 4 GiB of free space.

For a service that needs an exact block count, use `capacity` **instead of**
`capacity_gib`. For example, `"capacity": 1024` and `"capacity_gib": 48`
give Qwen2.5-14B the same 1,024 blocks. Set only one of these fields.

Each block covers 256 tokens. Lookup stops at the first missing or
unavailable block. CascadeKV splits requests longer than 1,024 blocks
across metadata messages. The engine's context and memory limits still apply.

### Choose a model

Set `model_config` in `io.json` to the absolute path of
the model’s `config.json`. The [service generator](../examples/prepare.py)
and [benchmark runner](../benchmarks/README.md) set this for you.
CascadeKV reads the layer count and attention dimensions from the model
or its `text_config` and checks the registered tensors at startup.

Use one uniform BF16 KVCache group. The
bundled templates cover TP=1 and TP=2 for Qwen and TP=1, 2, 4 and 8
for DeepSeek. For other supported group sizes, provide
a matching `benchmark-tp<N>.json` with one I/O core per rank.

| Attention | Layout on SSD | Supported TP |
| --- | --- | --- |
| GQA, MQA or MHA | One block with consecutive KV head shards | 1, 2, 4, 8 with even sharding or replication |
| MLA | One copy of the compressed KV and RoPE components | 1, 2, 4, 8 |

For page layouts, CascadeKV reads `num_key_value_heads` from the model
configuration. A value of 1 describes MQA. If absent, it defaults to
`num_attention_heads` (MHA). A `multi_query` flag alone is insufficient.
Either the KV head count must divide TP or TP must divide the KV head count.
Query heads must divide evenly across ranks and KV heads.

Each block has `min(num_key_value_heads, TP)` physical shards for page
layouts and one for MLA. Each group of consecutive ranks sharing a shard
stores one copy on SSD. The first rank in each group writes it. During a
shared read, any rank in the group can claim the next chunk.

| Example at TP=4 | Physical shards | Ranks per shard | Writers |
| --- | ---: | --- | --- |
| GQA, 8 KV heads | 4 (2 heads each) | (0), (1), (2), (3) | 0, 1, 2, 3 |
| GQA, 2 KV heads | 2 (1 head each) | (0, 1), (2, 3) | 0, 2 |
| MQA, 1 KV head | 1 (K and V pages) | (0, 1, 2, 3) | 0 |
| MLA | 1 (compressed KV and RoPE) | (0, 1, 2, 3) | 0 |

For page layouts, the head width comes from `head_dim` or `hidden_size / num_attention_heads`.
MLA uses `kv_lora_rank` and `qk_rope_head_dim`. CUDA requires 16-byte
aligned rows and supports up to 64 MLA layers. See [Ascend](ascend.md)
for its tensor layout. Hybrid or quantized KVCache groups are unsupported.

### Reuse a pool across TP sizes

For a TP change, keep the same storage backend and accelerator family.
Keep the model, weights, namespace, hash seed, page size and SSD capacity
unchanged. For MLA, also keep `max_num_batched_tokens` fixed.

1. Wait for a snapshot, stop vLLM, then stop `ckv-meta`.
2. Keep `model_config` unchanged. Update `ranks`, `cores`, device visibility
   and the vLLM TP size together.
   See [CPU and GPU placement](#assign-gpus-and-cpus).
3. Optionally [recalibrate](#offline-calibration) for the new TP size.
   Keep the same I/O profile path for the service and workers.
4. Reopen the same pool and repeat the [io_uring](io_uring.md#5-restart-and-check-the-cache-hit)
   or [SPDK](spdk.md#5-restart-and-check-the-cache-hit) cache hit check.
   Compare output with a cold run at the target TP. BF16 results can
   vary with TP.

Each MLA block contains the full compressed KV and RoPE data. Workers can
read it directly at any supported TP without a writer TP tag or resharding.
Only the distribution of read work and GPU copies changes.

Each GQA, MQA or MHA block records its physical shard count. If that count
stays the same, workers copy their shard directly, even when TP changes.
To read a wider shard, workers share the read and select their own heads.
To read narrower shards, each worker merges consecutive shards.
If a wider shard cannot fit in shared memory, vLLM can reuse a shorter
prefix and compute the rest.

### Control MLA transfers

MLA transfer settings are local to each worker and do not affect the
storage layout or metadata session compatibility. The table below lists
CUDA defaults for both storage backends. For [HIP restore modes](hip.md#mla-restore-on-hip),
MI210 defaults to scatter and other GPUs try batch DMA first. HIP scatter
uses two streams by default, including when the batch DMA probe reports
that the API is unsupported.
Set `hip_mla_scatter_streams=1` to request a single scatter stream.

| Setting | Default | Effect |
| --- | --- | --- |
| `mla_batch_dma` | `false` | By default, copy each ready chunk to a temporary GPU buffer and scatter it into KV pages with a CUDA kernel. Set `true` to try direct batched copies from pinned host memory into GPU pages. |
| `mla_restore_high_priority` | `true` | Request high priority for active CUDA restore streams. This can reduce scatter scheduling delays. SSD read priority is [configured separately](#schedule-io). |

Check the worker log for the active mode. On CUDA, `MLA restore=scatter` uses
two streams per rank with four slots each. `MLA restore=batch_dma` uses
one stream with eight slots. Both modes support asynchronous restore.
If the startup probe reports that batch DMA is unsupported, CascadeKV
uses scatter. A failure during inference requires a restart.

### Optional InfiniBand H2D on CUDA

To copy directly from host staging to scattered GPU pages, build with
`-DCASCADEKV_RDMA=ON` and install the libibverbs development package
with DMA-BUF registration support. For a pip build, pass
`-Ccmake.define.CASCADEKV_RDMA=ON`. Omit `h2d_nics` to keep the default
CUDA transfers. The default build has no libibverbs requirement.

Set `h2d_nics` in `io.json` to one local InfiniBand device name per TP
rank, in rank order. For example, a two-rank job could use
`"h2d_nics": ["mlx5_0", "mlx5_1"]`. Check `nvidia-smi topo -m` and
`ibv_devinfo` for the local names, GPU proximity and active IB port 1.
The GPU must support GPUDirect RDMA and CUDA DMA-BUF export. Allow enough
locked memory to register the staging regions.

Each worker tests its GPU/NIC pair with a vector write and readback
before accepting restores. Check for `H2D=rdma` and `probe=passed`.
An incompatible pair fails startup. A transfer error stops the worker
without replaying a partial write.

The NIC uses two local RC queue pairs on the same port. It issues RDMA
reads from host memory directly into MLA or cross-layer KV pages without
a GPU scatter kernel. Each restore waits for the producer stream supplied
by vLLM or SGLang and any overlapping snapshot before reusing the pages.
The worker publishes completion once the NIC writes are visible to CUDA.
This mode takes precedence over the MLA transfer settings above.
It leaves SSD I/O and D2H writeback unchanged.
GQA restores use CUDA 2D copies whenever the stored and requested KV
shard counts differ. This handles strided source or destination rows
without issuing a NIC operation for each row.
For SGLang pools with separate K and V tensors, omit `h2d_nics` to use CUDA.

For MLA, set `"h2d_rdma_qd": 4` alongside `h2d_nics` in `io.json` to
pipeline four H2D chunks per worker. MLA also supports 8 and 16.
The default of 1 waits for each chunk and is the only option for GQA.
This limit is independent of SSD `read_qd`. The two queues
split reads into operations of at most 512 KiB. The worker checks both
completion sequences before making a group of writes visible to CUDA.
Overlapping page mappings are serialized.

To check restored bytes on one idle GPU, build the io_uring tests with
`-DCKV_TEST_REAL_GPU=ON` and
run the following with `TMPDIR` on an O_DIRECT filesystem. Substitute
the NIC for that GPU.

```bash
CKV_TEST_H2D_NIC=mlx5_0 python tests/hardware/cuda/portable_gpu.py build
CKV_TEST_H2D_NIC=mlx5_0 ctest --test-dir build -R rdma_window --output-on-failure
```

### Set the host memory budget

By default, SPDK and io_uring budget **20 GiB × TP** of host memory
for KV transfers. Leave `staging_gib` unset to follow the TP size.
At TP=1, 2, 4 and 8 the total is 20, 40, 80 and 160 GiB respectively.

To set a fixed total, add `"staging_gib": 32` to `io.json` or the
benchmark's `io` object. This gives the entire instance 32 GiB at any
TP size. Use a whole number from 1 to 1,024. Both backends count shared
buffers once and divide the remaining memory according to the KV layout.
A shared write buffer can serve a prefix once all its shards have reached
host memory, even while the SSD write is pending.
The budget covers transfer buffers. It guarantees neither a fixed amount
of reusable CPU cache nor a limit on total process memory. Allow additional
memory for vLLM, the storage driver and the OS.

For Qwen2.5-14B with the same TP on save and restore, workers split
the remaining space evenly. Alignment and whole blocks can leave a
small part of the budget unused. When a pool contains blocks written with
fewer physical shards, the service reserves space for shared reads before
dividing the remaining memory among workers.

| GPUs | Total | Shared writes | Private per worker |
| ---: | ---: | ---: | ---: |
| 1 | 20 GiB | 1,008 MiB | 19,440 MiB |
| 2 | 40 GiB | 1,008 MiB | 19,968 MiB |

A prefix can exceed the private staging space of a worker.
CascadeKV copies one window of blocks to the GPU, reuses the slots after
those copies finish and reports the request ready after the last window.
For example, a Qwen2.5-14B worker at TP=1 can restore a 32,768-token
prefix (6 GiB) with a 1 GiB staging budget. The destination KV pages
must still fit in GPU memory.

Replicated KV heads and MLA can share read windows. For example, the
two-GPU DeepSeek-V2-Lite profile uses about 36 GiB of its 40 GiB total
for shared reads, flags and writes. Rank 0 uses the remainder for private
buffers. Check [shared memory for io_uring](io_uring.md#staging-memory)
or [huge pages for SPDK](spdk.md#staging-memory).

### How workers share reads

With one worker per stored shard, each worker reads its own shard.
When multiple workers need the same chunk, one can read it into shared
host memory. Each worker can start its GPU copy as soon as the chunk
arrives. Waiting for a peer consumes no read queue credit. The slot is
reusable after all copies finish.

Only the first rank of each replica group writes its shard. For MLA,
rank 0 writes one copy of the compressed KV and RoPE data. Leave
`mla_read_pool_mib` unset for automatic sizing. A manual override must
leave room for at least one private block on rank 0.

### Assign GPUs and CPUs

Set `ranks` to the number of GPUs in the TP group. Assign one distinct
I/O CPU per worker in `cores`, in visible device order. The table uses
CUDA. On [HIP](hip.md#device-selection), use `ROCR_VISIBLE_DEVICES`.
Reserve another CPU for `snapshot_core`. Prefer CPUs on the same NUMA
node as the GPUs and SSDs.

| Setting | One GPU | Two GPUs |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES` | `0` | `0,1` |
| vLLM `--tensor-parallel-size` | `1` | `2` |
| `io.json` → `ranks` | `1` | `2` |
| `io.json` → `cores` | `[48]` | `[48, 49]` |
| `io.json` → `snapshot_core` | `50` | `50` |

The IDs are examples. Check the accelerator topology (for example,
`nvidia-smi topo -m` on NVIDIA) and `lscpu -e=CPU,NODE` to choose local CPUs.

### Schedule I/O

`read_qd` limits outstanding reads **per worker**. A worker waiting for
a peer's data uses no read credit. For shared reads, only the rank
that claims a chunk spends a credit. SPDK can split one read into
several NVMe commands. Use `read_priority` to favor
prefix restores over writes.

| Setting | io_uring | SPDK |
| --- | --- | --- |
| `read_qd` | Default 32, range 1–128 | Default 4, range 1–256 |
| `read_priority` | `true` uses software scheduling. | `true` requires NVMe weighted round robin (WRR) on every selected controller. |

The [comparison runner](../benchmarks/README.md#spdk) and
[Long Doc QA](../benchmarks/long_doc_qa/README.md#spdk) set SPDK
`read_qd` to 4 per rank, overriding the input depth. Persistent
services use the configured depth or the backend default.
The [Llama TP=8 comparison](../benchmarks/llama70b_tp8/README.md)
uses `read_qd=4` and `read_priority=false` on both backends.

### Save the prefix index

Both backends save a snapshot of the index that maps prompt prefixes
to KV data on the SSD. A snapshot contains only the index. Keep the
underlying KV data too.

`snapshot_interval_ms` controls how often `ckv-meta` checks for changes
to the index. The default is 5,000 ms. Wait for the snapshot message,
stop vLLM and then stop `ckv-meta`. A crash can lose changes since the
last completed snapshot. To check recovery, follow the restart steps for
[io_uring](io_uring.md#5-restart-and-check-the-cache-hit) or
[SPDK](spdk.md#5-restart-and-check-the-cache-hit).

### Restart the metadata socket

Use an absolute socket path in a private local directory owned by the
service user (mode `0700`). The quick starts create one with `mktemp -d`.
For `metadata.sock`, reserve the adjacent file `metadata.sock.lock` for
`ckv-meta`. The service takes an exclusive lock before opening storage.
The file stays on disk after exit. Its presence alone does not mean a
service is running. Never remove or replace it while the service runs.
The lock covers one socket path. Keep only one service per pool.

After a crash, restart `ckv-meta` with the same path. It checks whether
the previous socket belongs to this service and can safely be reclaimed.

If the lock is held, check for an existing service. If the socket cannot
be verified, startup stops without removing it. Check the service logs and
`ss -xlpn`. Confirm the previous service has stopped and the path belongs to
it before moving the stale entry aside. Alternatively, choose a fresh
private socket path and update `metadata_socket` in `connector.json`.
Wait for `CascadeKV metadata ready` before starting workers. A socket
file can survive a crash.

Metadata sockets have a five-second timeout per blocking send or receive.
After a timeout, disconnect, malformed reply or failed completion fence,
the client shuts down both its RPC and completion channels. It cannot
match a late reply to a request, so it fails subsequent calls without
replaying writes or sending cleanup requests on that session. An explicit
service rejection with a valid reply leaves the RPC channel usable.
Check `ckv-meta` logs and restart the affected engine with a fresh client.
If outstanding leases or writes remain quarantined, stop all attached
engines before restarting the metadata service.

## Connect vLLM to CascadeKV

In `connector.json`, keep `"kv_role": "kv_both"` so the same vLLM
instance can save and restore prefixes. The connector accepts only the
following keys in `kv_connector_extra_config`. Unknown keys fail at startup.
Use nonempty strings for the three required fields and JSON booleans for
the two optional fields.

| Setting | Required or default | Purpose |
| --- | --- | --- |
| `io_config` | Required | Path to the I/O profile passed to `ckv-meta`. Use an absolute path if the services start in different directories. |
| `metadata_socket` | Required | The [absolute socket path](#restart-the-metadata-socket) passed as the last argument to `ckv-meta`. |
| `cache_namespace` | Required | A stable name for this model and its weights. Use a separate namespace and pool when switching weights. |
| `async_restore` | `true` | Allow other ready requests to run during restore. For synchronous restores, set `false` and start vLLM with `--no-async-scheduling`. |
| `save_decode` | `false` | Save new complete 256-token KV blocks formed during decoding for reuse by later requests. |

With `save_decode` enabled, a 253-token prompt can produce a cacheable
block once the model has computed KV for three more tokens. Partial
blocks are never written. This can improve reuse across conversation
turns at the cost of additional writes.

`async_restore` controls how vLLM waits for KV data. The separate
`--no-async-scheduling` flag controls vLLM's scheduler. A worker waiting
for a shared chunk can time out after 30 seconds. This timeout applies to
one chunk. A restore error can stop the vLLM 0.18.0 engine.

### Reuse cached prefixes after a restart

Set `PYTHONHASHSEED` to a fixed decimal value from 0 to 4294967295
before starting vLLM. Keep the same seed, model path, revision, weights,
namespace, model dtype, KV cache dtype setting, page size and prefix
hash algorithm. Use the same KV layout. For MLA, also keep
`max_num_batched_tokens` fixed because different prefill splits
can change BF16 values. See [reuse across TP sizes](#reuse-a-pool-across-tp-sizes)
for the supported layouts.

## Offline calibration

On ROCm use `ROCR_VISIBLE_DEVICES` in place of `CUDA_VISIBLE_DEVICES`
in these examples. Keep CUDA and HIP profiles in separate directories.

SPDK and io_uring look for one optional `calibration.json` in the directory
of the I/O profile, regardless of the profile's name. Without it, transfers
use **1 MiB or one KV block, whichever is smaller**. Neither backend runs a
performance probe, writes measurements or compares hardware, paths, TP or
queue depth against past runs at startup. The metadata service needs no GPU for sizing.

To tune transfer sizes, stop the workers and `ckv-meta`. Run the CUDA or HIP
calibrator for your backend once with an idle GPU and SSD. Use the same
`conf` as in the quickstart. Replace the measurements only on success.

**io_uring** needs 256 MiB of scratch space on the target filesystem.
The probe writes a private temporary file.

```bash
CUDA_VISIBLE_DEVICES=0 "$CKV_PREFIX/bin/ckv-calibrate" "$conf/io.json" > "$conf/calibration.json.tmp" &&
  mv "$conf/calibration.json.tmp" "$conf/calibration.json"
```

**SPDK** needs exclusive access to an [existing named pool](pool.md#prepare-a-named-spdk-store).
The probe reads committed blobs. On an empty pool it writes scratch data
to allocated blobs without changing the snapshot. It never formats a store.

```bash
CUDA_VISIBLE_DEVICES=0 ckv-calibrate "$conf/io.json" > "$conf/calibration.json.tmp" &&
  mv "$conf/calibration.json.tmp" "$conf/calibration.json"
```

Keep passing `io.json` to `ckv-meta` and keep `io_config` in `connector.json`
unchanged. The service logs `source=calibration.json` or `source=default`
and `chunk_bytes`. Keep the file unchanged while the service is running.
Move it aside before restarting to restore the default. Put profiles that
need different measurements in separate directories. See the
[benchmark example](../benchmarks/README.md#calibrate-before-launch).

The tool writes a JSON object with measured bandwidths (`ssd_gib_s`,
`h2d_gib_s`), CPU cost (`control_us`), the fast transfer range per member
(`dseq_kib`, `dseq_max_kib`), member count (`ssd_count`) and stripe size
(`stripe_kib`). The sizing algorithm uses these values with the current
block size. An unreadable or malformed file, invalid measurements or a file
larger than 8 KiB produces an error. Fix it, move it aside or rerun the tool.

Keep `calibration.json` beside the I/O profile used by the service and
workers. Inline calibration settings are rejected. Rerun the tool when
the hardware or storage configuration changes.

## How CascadeKV chooses the chunk size

A **chunk** is the part of a KV block transferred in one I/O. Smaller
chunks let the GPU start copying while the SSD reads the rest of the
block. Larger chunks reduce the number of operations the CPU must manage.

Check `selected=` in the tool output (KiB) or `chunk=` in the worker
log (bytes). For example, `selected=1024 KiB` and `chunk=1048576`
both mean 1 MiB. After changing devices, CPU placement or queue depth,
you can rerun the tool to update the measurements.

<details>
<summary>Calculation and rounding</summary>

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

With io_uring, the probe measures aggregate read bandwidth on the target
filesystem by reading a prewritten temporary file with `O_DIRECT`. It
doubles the I/O size from 32 KiB up to the smallest of 8 MiB, one KV
block and the buffer budget per request. For blocks smaller than 32 KiB,
it starts at the largest power of two that fits.

One additional constraint keeps the choice within the SSD's fast range.
By default, the probe considers consecutive sizes around the peak that
reach at least 95% of the best measured mean read bandwidth.

For the derivation, see Section 5.2 of the
[CascadeKV paper at FAST '27](https://www.usenix.org/conference/fast27/presentation/yang-xinchen).
The [shared sizing code](../cascadekv-core/include/ckv/chunk_sizing.h)
also accounts for the upper end of the measured range.

</details>
