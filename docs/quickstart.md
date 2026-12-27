# SPDK quickstart

Serve **Qwen2.5-14B BF16 on one GPU and one NVMe SSD** with vLLM 0.18.0.
The vLLM benchmark and ShareGPT ran on one A100 40 GB and one Samsung
PM1743 3.84 TB. This example reserves 25 GiB of host staging. For two
GPUs, use the [TP2 profile](../examples/qwen2.5-14b-tp2/), select two visible
GPUs and set `--tensor-parallel-size 2`. For a mounted filesystem, see
[io_uring](io_uring.md).

Use Linux with Bash, Python 3.10+, jq, a C++17 compiler, CMake 3.22+ and
CUDA Toolkit 13. Run commands from the repository root. If you completed
[Getting Started](getting-started.md), reuse the checkout and SPDK build.
Resume at `export SPDK_ROOT` in step 1.

```bash
git clone --branch fast-ae https://github.com/BUAA-OSCAR/CascadeKV.git
cd CascadeKV
```

> [!WARNING]
> Raw NVMe writes destroy data. Use only dedicated scratch SSDs.
> Verify the PCI address and ensure no other application uses this device.

## 1. Build SPDK and the connector

Install the SPDK build dependencies and the json-c development package.
Build the pinned SPDK source tree with shared libraries. The Blobstore
map adapter uses the matching source headers. Run the exports in
every new shell that uses CascadeKV.

```bash
git submodule update --init --recursive
(cd spdk && ./configure --with-shared && make -j8)
export SPDK_ROOT="$PWD/spdk"
export LD_LIBRARY_PATH="$SPDK_ROOT/build/lib:$SPDK_ROOT/dpdk/build/lib:$SPDK_ROOT/isa-l/.libs:$SPDK_ROOT/isa-l-crypto/.libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pip install '.[vllm]'
command -v ckv-meta
```

An explicit `-DSPDK_ROOT` takes precedence over the environment. For an
A100 build on a host without GPUs, set `CUDAARCHS=80` before installing
or pass `-DCMAKE_CUDA_ARCHITECTURES=80` to CMake.

## 2. Configure storage

Copy the [SPDK profile](../examples/qwen2.5-14b-tp1/io.json) and generate a
[connector configuration](../examples/qwen2.5-14b-tp1/connector.json) in a private
directory. Save the printed path for the second terminal and for restarts.

```bash
ex=examples/qwen2.5-14b-tp1
conf=$(mktemp -d "$HOME/ckv.XXXXXXXX")
cp "$ex/io.json" "$conf/"
jq --arg dir "$conf" '.kv_connector_extra_config |=
  (.io_config = ($dir + "/io.json") | .metadata_socket = ($dir + "/meta.sock"))' \
  "$ex/connector.json" > "$conf/connector.json"
echo "$conf"
```

Edit `$conf/io.json` for your host.

| Resource | Setup |
| --- | --- |
| SSD | Replace `YOUR_NVME_BDF` with the PCI address of one SPDK-bound scratch SSD. Allow about 50 GiB for 1,024 blocks of 48 MiB, plus the 1 GiB offset and Blobstore metadata. |
| CPUs | Choose two distinct cores on the GPU NUMA node. Set `cores` to a one-element list for the worker and `snapshot_core` to the service core. |
| Hugepages | Reserve 2 MiB hugepages for 25 GiB of private staging, 1 GiB of shared staging and SPDK overhead. |
| Device access | Run both processes as the same user with access to the SSD and hugepages. Set `read_priority` to `false` if the controller lacks weighted round robin support. |

To cache more blocks on a larger SSD, increase `capacity` in both copies
before creating the pool (for example, 43,690 blocks hold about 2 TiB of
KVCache).
Verify the device and range before setting `allow_raw_nvme` to `true`.
Use a fresh, zeroed range for a new pool. To recover an existing pool,
keep its storage settings and omit `--recreate-blobstore`, which destroys data.

## 3. Start the metadata service and vLLM

In the first terminal, start `ckv-meta` and leave it running. Use the same
`CUDA_VISIBLE_DEVICES` in both terminals. Calibration uses the first visible GPU.

```bash
CUDA_VISIBLE_DEVICES=0 ckv-meta "$conf/io.json" "$conf/meta.sock"
```

Wait for `CascadeKV metadata ready`. In a second terminal, activate the
same Python environment and repeat the SPDK exports from step 1.
Set `conf` to the directory printed in step 2. Keep the model path,
`cache_namespace` and numeric `PYTHONHASHSEED` stable across restarts.

```bash
export PYTHONHASHSEED=0 VLLM_NO_USAGE_STATS=1
conf=/path/from/step-2
MODEL=/path/to/Qwen2.5-14B
CUDA_VISIBLE_DEVICES=0 vllm serve "$MODEL" --served-model-name qwen \
  --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 1 --dtype bfloat16 --cpu-offload-gb 0 \
  --max-model-len 33024 --block-size 16 --max-num-seqs 64 \
  --gpu-memory-utilization 0.95 \
  --enable-prefix-caching --no-async-scheduling --enforce-eager \
  --kv-transfer-config "$(cat "$conf/connector.json")"
```

## 4. Verify a request and restart recovery

The first client to connect triggers index recovery. For a fresh pool,
look for `CascadeKV recovered 0 committed blocks` and
`CascadeKV Block Table snapshot interval=5000 ms` in the service log.
The worker should report `CascadeKV NVMe secondary rank 0`.

In a third terminal, send a 513-token prompt. The first 512 tokens form
two complete KVCache blocks.

```bash
curl -fsS http://127.0.0.1:8000/health
python - <<'PYREQ' | curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' --data-binary @-
import json
print(json.dumps({"model": "qwen", "prompt": [42] * 512 + [43], "max_tokens": 1}))
PYREQ
```

A response with `choices` confirms inference. An immediate replay may hit
GPU memory. Use the following check on a fresh pool with no other requests.

1. Wait for `CascadeKV snapshot blocks=2` in the service log.
2. Stop vLLM and wait for its workers to exit. Then stop `ckv-meta` with
   Ctrl+C and wait for it to exit.
3. Restart `ckv-meta`, then vLLM, with the same settings. Look for
   `CascadeKV recovered 2 committed blocks` when the first client connects.
4. Read the counter below, send the same prompt again, then read the
   counter in the same vLLM process. A higher value confirms external reuse.

```bash
curl -fsS http://127.0.0.1:8000/metrics | grep '^vllm:external_prefix_cache_hits_total'
```

## Configuration

- **Restore.** CascadeKV restores requests asynchronously by default,
  including with `--no-async-scheduling`. To also overlap vLLM scheduling
  with execution, pass `--async-scheduling`. For synchronous restores, set
  `async_restore` to `false` in `kv_connector_extra_config` and keep
  `--no-async-scheduling`.
- **Chunk sizing.** To calibrate a new CUDA/SPDK pool, set `auto_calibrate`
  to `true` and start `ckv-meta` with `--recreate-blobstore` on disposable
  drives only. The service measures aggregate SSD bandwidth at `read_qd`,
  H2D bandwidth and control overhead. It reuses a compatible
  `io.json.calibration.json` even when recreating the pool. Keep this file
  for workers and restarts. Use a new profile path to recalibrate.
  A complete `chunk_sizing` object in the profile bypasses the probe.
  Without either option the sizing model uses built-in estimates.
- **Capacity.** Match `capacity` in both JSON files. The example reserves
  25 GiB of private host staging for one rank. The default `staging_gib` is 50.
  Budget up to eight additional KVCache blocks per GPU for writeback
  snapshots (384 MiB in this TP1 example).
- **Long prefixes.** Each metadata message covers up to 1,024 blocks of
  256 tokens. Grouped restores, including async restores, must fit the
  request's private blocks in each rank's staging pool. Divide staging
  bytes by `block_bytes` and round down. With 25 GiB and 48 MiB blocks,
  that is 533 blocks (136,448 tokens) before the model length limit.
  Shared hits use separate storage.
- **Sharing.** Engines sharing a pool use the same socket, model settings,
  `cache_namespace` and `PYTHONHASHSEED`. Give each engine a unique ID and
  distinct worker cores. Reserve a separate `snapshot_core` for `ckv-meta`.
- **Recovery.** The service snapshots committed blocks when the index
  changes. Set `snapshot_interval_ms` in `io.json` to change the 5000 ms
  default. A crash can lose changes since the last completed snapshot.
  For an older pool, first recover with the original configuration. After
  migration, `shm_id` and `read_priority` may change between restarts.
  After a worker crash, stop all peers before restarting the service to
  release outstanding leases. Remove stale socket or barrier files only
  after confirming their owners have exited.
