# CascadeKV with io_uring

For AMD MI210, use the [HIP installation and device selection guide](hip.md)
with this backend. The quickstart below uses CUDA.

Store the KV cache in a dedicated directory on a mounted filesystem.
The quickstart uses a local SSD.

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
CMake 3.22+, CUDA Toolkit 13, pkg-config and curl. Enable io_uring and
install the development packages for liburing, json-c and zlib.

If you already have the repository, skip the clone and change to its root.

```bash
git clone https://github.com/BUAA-OSCAR/CascadeKV.git
cd CascadeKV
```

The command below targets an A100. For another GPU, replace `80` with
[its architecture number](configuration.md#choose-the-gpu-architecture).

```bash
python -m pip install 'pybind11>=2.12' 'vllm==0.18.0'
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

#### Set up your shell

Run these exports in both service terminals.

```bash
b="$PWD/build/uring"
export CKV_PREFIX="$b/install"
export PYTHONPATH="$CKV_PREFIX${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CKV_PREFIX/cascadekv${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONHASHSEED=0
```

The [pool tools](pool.md) are installed alongside the service in
`$CKV_PREFIX/bin`. Use `ckv-pool` from this directory for file pools.

For a benchmark, continue to [Verify](#verify) and then choose a
[model](#benchmarks). For a persistent service, continue with step 2.

### 2. Configure the cache

**Terminal 1.** Choose a new pool directory on a mounted SSD. Check
the mount, then generate the service configuration from the model template.

```bash
ssd=/mnt/ssd
findmnt -T "$ssd"
df -h "$ssd"
ex=examples/qwen2.5-14b
MODEL=/path/to/Qwen2.5-14B
conf=$(mktemp -d "$HOME/ckv-XXXXXX")
python3 examples/prepare.py "$ex" --model-dir "$MODEL" --storage-path "$ssd/ckv-qwen" --output "$conf"
```

Keep the printed directory for terminal 2 and future restarts. The
generator writes `io.json` and `connector.json` with matching absolute
paths. Check `storage_path`, `cores` and `snapshot_core` in `io.json`.
Use a different CPU for snapshots and each I/O worker.

The one-GPU profile uses **20 GiB of staging memory**. On first launch,
the service requests **1 TiB of KV storage**. Allow extra space for
metadata. For a smaller test on a new pool, set `capacity_gib` to `48`
and `staging_gib` to `1` before starting the service.

### 3. Start the services for the first time

**Terminal 1.** Start the metadata service. It creates the cache files
and uses the default chunk size unless `calibration.json` is beside
`io.json`. Leave this terminal open.

```bash
"$CKV_PREFIX/bin/ckv-meta" "$conf/io.json" "$conf/metadata.sock"
```

**Terminal 2.** Wait for `CascadeKV metadata ready`. Repeat the
[shell exports](#set-up-your-shell), set `conf` to the directory printed
in step 2 and set `MODEL` to your local weights directory.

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
the same pool in terminal 1 with the original configuration.

```bash
"$CKV_PREFIX/bin/ckv-meta" "$conf/io.json" "$conf/metadata.sock"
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
To tune the default 1 MiB transfer size, [calibrate offline](configuration.md#offline-calibration).

### Storage layout

Use a mounted filesystem with 4 KiB-aligned direct I/O, locking and
directory sync. We tested ext4, XFS, F2FS, Btrfs and NFSv4.1 over RDMA.
Run only one `ckv-meta` per pool, on the same host as its workers.

| Setting | What to set |
| --- | --- |
| `storage_path` | Absolute path to a dedicated pool directory. Choose a new path for a new pool. |

The benchmark launcher chooses a temporary storage path. At the
[1 TiB example budget](configuration.md#size-the-cache), Qwen2.5-14B
fits 21,845 blocks and DeepSeek-V2-Lite fits 138,084. Both counts stay
the same at TP=1, 2, 4 and 8.

The service tries to reserve space for each file (about 1 GiB) up front.
If the filesystem lacks preallocation, CascadeKV sets the file length
and allocates space as it writes. Check free space and quotas before
filling the pool. A full filesystem or exceeded quota during preallocation
still stops pool creation. Leave room for
metadata and the filesystem. The benchmark checks for another 4 GiB of
free space. To change the block count of a persistent pool, create a new
pool and keep the original one intact.

At 1 TiB the two examples use 1,041 and 1,023 data files respectively.
Creation allocates and closes one file at a time. Reopening a pool checks
file metadata by name. The live owner also probes the first file for direct
I/O support. No process keeps an open descriptor for every data file.

A worker opens a data file when it issues physical I/O and closes it
when the last outstanding completion for that request arrives. Queued
requests and shared-read followers use no data descriptors. Each worker
needs at most `read_qd` simultaneous data descriptors, plus its sockets,
directories, staging, ring and other runtime files. Each open rechecks
the file type, filesystem, link count, inode and size. Snapshot sync and
offline transfers open one data file at a time. No file registration or
descriptor cache is required.

### Staging memory

The two-GPU DeepSeek profile uses about 36 GiB of its 40 GiB budget
for shared reads, completion flags and writes. Check `df -h /dev/shm`
in the environment that runs vLLM. Rank 0 uses the remaining 4 GiB for
private buffers. See [shared reads](#shared-reads)
for how the workers share data.

## Benchmarks

Run [vLLM or ShareGPT](../benchmarks/README.md#io_uring) for Qwen2.5-14B or
DeepSeek-V2-Lite. The same runner supports LMCache Disk and Mooncake SSD.
The io_uring runner removes its temporary pool on exit. Use the
[quickstart](#quickstart) for a persistent service.

## Verify

For the full host suite and cross-backend pool checks, see the
[test guide](../tests/README.md).

Use the [build and shell setup](#1-build-and-install) from
step 1. The host tests need at least 2 GiB free on the SSD and can run
without a GPU. Replace the example path with a writable directory.
Check the device and free space before running the tests.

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
[one-GPU template](../examples/qwen2.5-14b/benchmark.json). It checks that a
repeated prompt restores 512 tokens from storage and generates the same token.

The smoke test writes a two-block prefix, fills every host staging slot
with other blocks and clears vLLM's prefix cache. The SSD pool must retain
all of those blocks while the background recycler runs. The test allows
for up to one eighth of the pool to be reserved for recycling. With the
1 GiB staging budget and Qwen2.5-14B, it uses 10 staging slots and 14 SSD
blocks. The trace must show exactly two blocks (96 MiB) read from storage.

```bash
python3 tests/storage/io_uring/uring_worker.py "$b/ckv-meta" "$b/uring_gpu_test" offline
python3 tests/hardware/cuda/uring_vllm.py /path/to/Qwen2.5-14B "$b/ckv-meta" "$TMPDIR"
```

## Recovery and KV layouts

### What survives a restart?

Keep the pool directory intact. The `layout` file must end in
`/uuid:<UUID>` with a version 4 UUID. The service and offline tools reject
older pools identified by an absolute path, even at their original location.
Leave those pools untouched. Choose a new, empty `storage_path` and
repopulate the cache. Editing `layout` cannot convert existing snapshots.

On restart, `ckv-meta` checks `metadata/snapshot_A.dat` and
`metadata/snapshot_B.dat` and loads the newest valid
[prefix index](configuration.md#save-the-prefix-index).

Keep the [model and connector settings](configuration.md#connect-vllm-to-cascadekv)
stable, including the prefill token limit for MLA. See the
[restart check](#5-restart-and-check-the-cache-hit) to verify recovery.

**Page-layout pools with a UUID.** The first model connection upgrades
older writer-TP tags in both snapshots in place. KV data files stay unchanged.
If interrupted, reopen the pool with the new release to finish the upgrade.
Keep a separate copy before upgrading if you need to run an older release
again. Offline inspection and verification leave snapshots untouched.

### Move a KV cache pool

To copy cached prefixes between io_uring and SPDK, follow the
[offline pool migration guide](pool.md).

You can move a [UUID-based pool](#what-survives-a-restart) to another
directory, filesystem or host and reuse cached prefixes. The copy keeps
the same UUID. Point the service and all its workers at the same copy.

1. Wait for a completed snapshot, then stop vLLM and `ckv-meta`.
2. Copy the entire pool to an empty directory or remount it at the
   destination. If the path changed, update `storage_path` in `io.json`.
3. Optionally [recalibrate on the destination](configuration.md#offline-calibration).
   Restart both services with the same I/O profile and
   [verify a cache hit](#5-restart-and-check-the-cache-hit) with a
   previously cached prompt before removing the source copy.

### Supported KV layouts

CascadeKV selects the layout automatically. If the layout is incompatible,
the service refuses to open the pool and leaves its files intact.

For a new model profile, follow [Choose a model](configuration.md#choose-a-model).
To
[reuse a pool at a different TP](configuration.md#reuse-a-pool-across-tp-sizes),
keep the same pool directory. Each shared Qwen split needs about 48 MiB
in `/dev/shm`.

### Shared read timeouts

For shared reads, the first rank to claim a chunk owns its buffer until
the read completes.
If the chunk is still in progress 30 seconds after the waiting rank
queued its request, that rank reports a restore timeout. It leaves the
owner's buffer and completion flag intact.

Check the other ranks and storage for stalls. Stop all workers before
restarting the metadata service and vLLM with the same pool.

### Shared reads

A shared host window holds one block, with a region for each physical shard.
Only the first rank of each [replica group](configuration.md#choose-a-model)
writes its shard and uses private write buffers.
With DeepSeek-V2-Lite at TP=2, 4 or 8, all GPUs hold the same MLA data.
Only rank 0 copies it back to the host and writes it to disk.

The first rank to claim each chunk reads it into shared host memory.
Different ranks can read different chunks of the same block.
Each rank can copy a chunk to its GPU as soon as that chunk is ready.
Waiting for a peer uses no SSD queue credit. The slot is reusable after
all GPU copies finish. See [shared read timeouts](#shared-read-timeouts).

See [MLA transfer settings](configuration.md#control-mla-transfers) to
use the default scatter kernel or opt in to batch DMA.

For multi-GPU MLA, leave `mla_read_pool_mib` unset for automatic sizing. To choose a
shared read payload size, specify it in MiB. Rank 0 gets the space left
after shared writes, reads and flags. Allow at least one private block.
If no new read slot fits, vLLM can reuse the available prefix and
recompute the rest.
