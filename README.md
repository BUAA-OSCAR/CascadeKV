<h1 align="center">
  <img src="docs/assets/cascadekv.png" alt="CascadeKV" width="480">
</h1>

<p align="center">
  Efficiently <ins>Cascad</ins>ing I/O Stages for Fast LLM <ins>KV</ins>Cache Access
</p>

<p align="center">
  <a href="#key-features">Key Features</a> ·
  <a href="#repository-guide">Repository Guide</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#citation">Citation</a> ·
  <a href="#contact">Contact</a>
</p>

**CascadeKV** stores LLM KVCache on SSDs. Inference engines can reuse
shared prefixes, such as system prompts and conversation history, after
GPU eviction or a service restart.

## Key Features

- **Asynchronous Chunked I/O Pipeline.** Workers overlap SSD reads through
  [SPDK](spdk) or [io_uring](docs/io_uring.md) with GPU transfers of earlier chunks.
- **Read-Biased I/O Scheduler.** Prefill reads take priority over batched writes
  through hardware weighted round robin on supported NVMe controllers or
  software scheduling with io_uring.
- **KVCache-Native Concurrency Control.** Concurrent requests pin the blocks
  they need while CascadeKV evicts unused blocks in the background.
- **Persistent and Recoverable Shared Prefix Index.** `ckv-meta` shares a
  prefix index across compatible engines on the same host and restores it
  from a durable snapshot after a restart.
- **Native vLLM Integration.** Use [`--kv-transfer-config`](examples/qwen2.5-14b-tp2/connector.json)
  with CUDA or [vLLM-Ascend](#ascend-npu) for synchronous or asynchronous
  KVCache restores.

## Repository guide

The [connector](cascadekv-connector/) passes vLLM requests to the
[C++ core](cascadekv-core/). The scheduler looks up prefixes through
`ckv-meta`. Each GPU worker reads and writes its own KVCache directly.

| Path | What to look for |
| --- | --- |
| [cascadekv-core/](cascadekv-core/) | Shared metadata, index recovery and chunk sizing. |
| [storage/spdk/](cascadekv-core/storage/spdk/) | Direct NVMe access, striping, hardware queue priorities and Blobstore. |
| [storage/io_uring/](cascadekv-core/storage/io_uring/) | Preallocated files, direct I/O, software read priority and A/B snapshots. |
| [cascadekv-core/runtime/](cascadekv-core/runtime/) | Shared prefix matching, read and save plans, staging, chunk scheduling and writeback. |
| [runtime/cuda/](cascadekv-core/runtime/cuda/) and [runtime/ascend/](cascadekv-core/runtime/ascend/) | GPU and NPU backends for KVCache snapshots and host transfers. |
| [cascadekv-connector/](cascadekv-connector/) | vLLM callbacks, GPU and NPU tensor registration, and Python bindings. |
| [spdk/](spdk) | Pinned upstream submodule providing the NVMe driver, DMA memory and Blobstore. |
| [examples/](examples/) | `connector.json` configures vLLM integration. `io.json` describes devices, CPU placement and storage geometry. |
| [tests/](tests/) | Host tests, Python connector checks and a destructive [NVMe hardware test](tests/nvme_roundtrip.cpp). |
| [CMakeLists.txt](CMakeLists.txt) and [pyproject.toml](pyproject.toml) | Native build targets, Python packaging and the vLLM version. |
| [AE/](AE/) | Experiment drivers, baseline patches and result checks. |

## Quickstart

The default build uses SPDK with dedicated NVMe devices. To use a mounted
filesystem without rebinding drives, follow the [io_uring guide](docs/io_uring.md).
For one- and two-GPU benchmarks, see [Qwen2.5-14B](examples/qwen2.5-14b-uring/README.md)
and [DeepSeek-V2-Lite](examples/deepseek-v2-lite-uring/README.md).

Serve **Qwen2.5-14B in BF16 on two GPUs** with vLLM 0.18.0. This example
uses one metadata service, one engine and two tensor-parallel (TP) workers.
Use Linux with Bash, Python 3.10+, a C++17 compiler, CMake 3.22+ and
CUDA Toolkit 13. Clone the `fast-ae` branch and run the remaining commands
from the repository root.

```bash
git clone --branch fast-ae git@github.com:BUAA-OSCAR/CascadeKV.git
cd CascadeKV
```

> [!WARNING]
> Raw NVMe writes destroy data. Use only dedicated scratch SSDs.
> Verify the PCI addresses and ensure no other application uses these devices.

### 1. Build SPDK and the connector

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

### 2. Configure storage

Edit [io.json](examples/qwen2.5-14b-tp2/io.json) for your host. Review
[connector.json](examples/qwen2.5-14b-tp2/connector.json) alongside it.

| Resource | Example setup |
| --- | --- |
| SSD | Replace `YOUR_NVME_BDF` with the PCI address of an SPDK-bound SSD. Allow 49 GiB after the 1 GiB offset for 48 GiB of KVCache and Blobstore metadata. |
| CPUs | Reserve three distinct cores on the GPU NUMA node. The workers use cores 0 and 1. The service uses core 2 (`snapshot_core`). |
| Hugepages | Reserve 2 MiB hugepages. Allow 4 GiB per worker and 1 GiB for shared write staging, plus SPDK overhead. |
| Device access | Run all processes as the same user with access to the SSD and hugepages. Set `read_priority` to `false` if the controller lacks weighted round robin support. |

Verify the device and range before setting `allow_raw_nvme` to `true`.
A normal start only opens an existing CascadeKV Blobstore. For a new
pool, explicitly pass `--create-blobstore` once. CascadeKV reads only the
first 4 KiB of the configured range and refuses creation if it finds the
`SPDKBLOB` signature. **Creation can overwrite other data**, including
filesystems and pools with a damaged signature. Verify that the range
is disposable before you proceed. The destructive `--recreate-blobstore`
option is retained for existing experiment scripts. Keep it out of
normal startup and calibration commands.

### 3. Start the metadata service and vLLM

In the first terminal, start `ckv-meta` and leave it running. Use a private
directory. The socket path must match `metadata_socket` in the connector.
Use the same `CUDA_VISIBLE_DEVICES` for both processes. Calibration uses
the first visible GPU.

```bash
mkdir -p -m 700 /tmp/cascadekv
PROFILE=examples/qwen2.5-14b-tp2/io.json
# First start on a dedicated, disposable range only
CUDA_VISIBLE_DEVICES=0,1 ckv-meta --create-blobstore "$PROFILE" /tmp/cascadekv/meta.sock
```

For an existing pool, including one created during offline calibration,
use this command instead. Set `PROFILE` to the same profile used by the
workers.

```bash
CUDA_VISIBLE_DEVICES=0,1 ckv-meta "$PROFILE" /tmp/cascadekv/meta.sock
```

Wait for `CascadeKV metadata ready`. In a second terminal, activate the
same Python environment and repeat the SPDK exports from step 1.
Set `MODEL` to the local weights. Keep the model path, `cache_namespace`
and numeric `PYTHONHASHSEED` stable across restarts.

```bash
export PYTHONHASHSEED=0 VLLM_NO_USAGE_STATS=1
MODEL=/path/to/Qwen2.5-14B
CUDA_VISIBLE_DEVICES=0,1 vllm serve "$MODEL" --served-model-name qwen \
  --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 2 --dtype bfloat16 \
  --max-model-len 32768 --block-size 16 \
  --enable-prefix-caching --no-async-scheduling --enforce-eager \
  --kv-transfer-config "$(cat examples/qwen2.5-14b-tp2/connector.json)"
```

### 4. Verify a request and restart recovery

The first client to connect triggers index recovery. For a fresh pool,
look for `CascadeKV recovered 0 committed blocks` and
`CascadeKV Block Table snapshot interval=5000 ms` in the service log.
Each vLLM worker should report `CascadeKV NVMe secondary` with its rank.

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

### Configuration

- **Restore.** CascadeKV restores requests asynchronously by default,
  including with `--no-async-scheduling`. To also overlap vLLM scheduling
  with execution, pass `--async-scheduling`. For synchronous restores, set
  `async_restore` to `false` in `kv_connector_extra_config` and keep
  `--no-async-scheduling`.
- **Chunk sizing.** CUDA/SPDK uses an explicit `chunk_sizing` first,
  then a compatible `<profile>.calibration.json`. With neither available,
  the service normally measures SSD and host-to-GPU bandwidth and control
  overhead before accepting clients. Keep the generated file beside the
  profile for workers and restarts. Set `auto_calibrate` to `false` to use
  built-in estimates when no measurements are available.
- **Optional offline calibration.** Stop the service and all workers.
  Run `CUDA_VISIBLE_DEVICES=0,1 ckv-calibrate io.json > io.calibrated.json`
  and point both the service and connector at the new profile. Use a
  different output path to avoid truncating the input. The tool reads
  committed KV blocks even when the pool is full. In an empty pool it
  writes sample data to unused blobs without publishing cache entries.
  To create a pool as part of this step, pass `--create-blobstore` before
  the input path. Later starts use the regular open command.
- **Capacity.** Match `capacity` in both JSON files. The example reserves
  4 GiB of private host staging per rank. The default `staging_gib` is 50.
  Budget up to eight additional KVCache blocks per GPU for writeback
  snapshots (192 MiB per GPU in the Qwen2.5-14B TP=2 example).
- **Long prefixes.** Each metadata message covers up to 1,024 blocks of
  256 tokens. Grouped restores, including async restores, must fit the
  request's private blocks in each rank's staging pool. Divide staging
  bytes by `block_bytes` and round down. With 4 GiB and 24 MiB blocks,
  that is 170 blocks (43,520 tokens). Shared hits use separate storage.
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

### Ascend NPU

Use vLLM-Ascend 0.18.0 with matching PyTorch, `torch_npu` and CANN.
Source the CANN environment. For NVMe storage, follow step 1 and replace
the pip install command with the following.

```bash
CMAKE_ARGS="-DCASCADEKV_ASCEND=ON" python -m pip install .
```

Use a separate storage pool for Ascend. Set `block_bytes` to the size of
256 tokens of KVCache across all layers on one rank. The connector supports
contiguous FP16 or BF16 tensor pairs for GQA and MLA. Quantized and NZ
layouts are unsupported. Start with `--enforce-eager --block-size 128`
and a fixed numeric `PYTHONHASHSEED`.

### Optional io_uring backend

To store KV data in files on a mounted SSD, follow the [io_uring guide](docs/io_uring.md)
to build in a separate directory, test file I/O without a model and start
a small persistent service. You can skip the SPDK setup above for this path.

For a one- or two-GPU benchmark, choose
[Qwen2.5-14B](examples/qwen2.5-14b-uring/README.md) or
[DeepSeek-V2-Lite-16B](examples/deepseek-v2-lite-uring/README.md).
Both examples use a temporary cache and report latency and restore bandwidth.

### Development

For MLA debugging, `CASCADEKV_DEVICE_TRACE=1` enables CUDA timing in the
native transfer profiler. Leave it off for performance comparisons.

Run the [host tests](tests/) with the CUDA toolkit and runtime installed.
They use host buffers and require no GPU or SSD.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

After installing the package with vLLM, run the Python checks. The connector
tests use `build/ckv-meta-test` with a simulated snapshot device. The prefill
tests validate the experiment drivers offline.

```bash
python tests/test_connector.py
python tests/test_prefill.py
```

## Citation

If you use CascadeKV in your research, please cite our FAST '27 paper.

```bibtex
@inproceedings{yang2027cascadekv,
  title     = {{CascadeKV}: Efficiently Cascading {I/O} Stages for Fast {LLM} {KVCache} Access},
  author    = {Xinchen Yang and Xiaojian Liao and Xuzhao Liu and Xiongwei Zhu and Jiashun Suo and Yuanqiu Lv and Liang Wang and Limin Xiao},
  booktitle = {Proceedings of the 25th USENIX Conference on File and Storage Technologies (FAST '27)},
  year      = {2027}
}
```

## Contact

- Xinchen Yang — [yxcc@buaa.edu.cn](mailto:yxcc@buaa.edu.cn)
- Xiaojian Liao — [liaoxj@buaa.edu.cn](mailto:liaoxj@buaa.edu.cn) — [liaoxiaojian.github.io](https://liaoxiaojian.github.io/)

## License

CascadeKV is licensed under the [Apache License 2.0](LICENSE).
[SPDK and its dependencies](spdk/LICENSE) retain their own licenses.
