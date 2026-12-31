# AMD HIP setup

Run CascadeKV with vLLM on an AMD Instinct MI210. Choose
[io_uring](#io_uring-installation) for files on a mounted SSD or
[SPDK](#spdk-installation) for dedicated NVMe drives. You can create
a new cache and verify reuse on the same GPU.

We tested both backends on a single MI210 with vLLM 0.18.0 in eager
mode, BF16 and 16-token pages, using Qwen2.5-14B and DeepSeek-V2-Lite.
Multi-GPU HIP deployments have not been validated.

[Environment](#prepare-the-rocm-environment) · [io_uring](#io_uring-installation) · [SPDK](#spdk-installation) · [Verify reuse](#verify-cache-reuse-on-mi210) · [Benchmarks](#benchmarks)

## Prepare the ROCm environment

Use a Linux host with access to `/dev/kfd` and the GPU render node.
Install the ROCm 7.2.4 SDK with its HIP compiler, Python development
headers, CMake 3.22+, a C++17 compiler, pkg-config and json-c. Use a
dedicated virtual environment with pybind11 and ROCm builds of PyTorch
and vLLM.

Run the following commands from the repository root, then follow the
installation steps for your chosen backend. The installer uses a new
absolute directory and leaves the interpreter's site-packages unchanged.

```bash
export ROCM_PATH=/opt/rocm-7.2.4
export PYTHON="$(command -v python)"
export PYTORCH_ROCM_ARCH=gfx90a
export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
```

## io_uring installation

Install the zlib and liburing development packages. The HIP installer
uses io_uring by default.

```bash
export CKV_PREFIX="$PWD/build-mi210"
bash cascadekv-core/runtime/hip/install.sh "$CKV_PREFIX"
export PYTHONPATH="$CKV_PREFIX:${PYTHONPATH:-}"
export PATH="$CKV_PREFIX/bin:$PATH"
```

For a private liburing installation, add its library directory to
`LD_LIBRARY_PATH` and pass `-DURING_INCLUDE=/absolute/include` and
`-DURING_LIBRARY=/absolute/lib/liburing.so` after the prefix.
Continue with [device selection](#device-selection).

## SPDK installation

Build the [pinned SPDK libraries](spdk.md#1-build-and-install) and export
`SPDK_ROOT` and `LD_LIBRARY_PATH`. Skip the CUDA package installation.
Use a separate installation directory for SPDK.

```bash
export CKV_PREFIX="$PWD/build-mi210-spdk"
bash cascadekv-core/runtime/hip/install.sh "$CKV_PREFIX" -DCKV_STORAGE_BACKEND=spdk
export PYTHONPATH="$CKV_PREFIX:${PYTHONPATH:-}"
export PATH="$CKV_PREFIX/bin:$PATH"
```

Use the same build for the metadata service and the worker. Only the
worker and offline calibrator need a visible GPU. Follow the
[SPDK setup](spdk.md#2-configure-the-cache) for huge pages, PCI binding
and dedicated namespaces. Follow the [first-use or reopen steps](spdk.md#3-start-the-services-for-the-first-time)
for your devices. Skip formatting when reusing a store.

## Device selection

On mixed hosts, set visibility in the ROCm subprocess only. Do not change
the system ROCm link or add these exports to a CUDA login profile.

```bash
unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export ROCR_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONHASHSEED=0
export VLLM_ROCM_USE_AITER=0
"$PYTHON" -c 'import torch; assert torch.version.hip and torch.cuda.device_count()==1; print(torch.cuda.get_device_properties(0))'
"$PYTHON" -c 'from vllm.platforms import current_platform as p; print(p); assert p.is_rocm()'
```

If vLLM detects NVIDIA as well and cannot select ROCm, the optional
entry point in cascadekv-core/runtime/hip/rocm-select registers vLLM's
own ROCm platform selector. Install it only in the dedicated vLLM 0.18
ROCm environment and repeat the platform check. Do not install two
selectors for the same platform.

```bash
"$PYTHON" -m pip install --no-deps --no-build-isolation ./cascadekv-core/runtime/hip/rocm-select
```

## Verify cache reuse on MI210

Use the same HIP installation for `ckv-meta` and vLLM. Start at the
cache configuration step for [io_uring](io_uring.md#2-configure-the-cache)
or [SPDK](spdk.md#2-configure-the-cache). Keep `ROCR_VISIBLE_DEVICES=0`
in place of `CUDA_VISIBLE_DEVICES=0`. Pass `--attention-backend TRITON_ATTN`
to vLLM for Qwen or `--attention-backend TRITON_MLA` for DeepSeek.
Keep the HIP install prefix and ROCm exports in every terminal. Skip
the CUDA build and CUDA shell exports in the backend guides. Start
`ckv-meta` first and wait for `CascadeKV metadata ready`.

Send a prompt, wait for a snapshot and stop vLLM before stopping
`ckv-meta`. Restart both services on the same MI210 with the same pool
and repeat the prompt. Follow the [io_uring cache hit check](io_uring.md#5-restart-and-check-the-cache-hit)
or [SPDK cache hit check](spdk.md#5-restart-and-check-the-cache-hit)
to confirm that the prefix was restored.

## Benchmarks

Use [the shared launcher](../benchmarks/README.md#run-on-amd-gpus) with
`--rocm` for offline inference and ShareGPT, or the
[Long Doc QA runner](../benchmarks/long_doc_qa/README.md#mi210).
Only TP=1 has been validated on physical AMD hardware.

## Offline calibration and verification

Start with the default chunk size of up to 1 MiB. To tune it, stop the
workers and service. Run [offline calibration](configuration.md#offline-calibration)
on an idle MI210, using `ROCR_VISIBLE_DEVICES=0`. Keep the measurements
beside the matching HIP profile.

### Hardware tests

```bash
ctest --test-dir "$CKV_PREFIX/build" --output-on-failure
"$PYTHON" tests/connector/test_device_adapter.py -v
"$CKV_PREFIX/build/hip_dma_bench"
"$CKV_PREFIX/build/hip_mla_bench"
```

For io_uring, add `-DCKV_TEST_REAL_GPU=ON` to the installer command
to register the CUDA/HIP device tests. Set `TMPDIR` to a short writable
path on a local filesystem supporting direct I/O. Use an idle device.
The tests create private temporary pools and require no model weights.

```bash
ctest --test-dir "$CKV_PREFIX/build" -R '^uring_gpu_' --output-on-failure
```

For SPDK, check transfers in GPU and host memory before binding an SSD.

```bash
"$CKV_PREFIX/build/spdk_portable_gpu_test"
```

The portable test checks all 16 GQA writer/reader TP combinations with
one physical GPU, plus MLA scatter and batch DMA. For an opt-in NVMe
round trip, see the [manual NVMe check](../tests/README.md#manual-nvme-check).

## MLA restore on HIP

The HIP worker reads the restore mode from the I/O profile at startup.
Keep that file unchanged while the service and workers start. Omit both
mode fields to use the device default. MI210 selects scatter based on the
device name or PCI product name. Other boards and unknown names request
batch DMA first. GQA keeps its two-stream path.

MLA scatter defaults to two pipelined streams with queue depth 4 each on
all HIP devices. Each stream has its own full-block GPU scratch buffer.

| Mode | mla_batch_dma | hip_mla_scatter_streams | Queue depth per stream |
| --- | --- | --- | --- |
| Batch DMA | true | 0 | 8 |
| Single-stream scatter | false | 1 | 8 |
| Pipelined scatter | false | 2 | 4 |

Setting only `mla_batch_dma=false` selects two scatter streams. An omitted
or zero stream count also uses two streams whenever scatter is active.
Set `hip_mla_scatter_streams=1` to use one stream. A positive stream count
conflicts with an explicit batch request. If the batch DMA startup probe
reports that the API is unsupported, the worker uses two scatter streams.
Errors after submitting a live batch stop the transfer to avoid replaying
partial writes.

<details>
<summary>How the transfer benchmarks work</summary>

Each scatter stream owns a full-block scratch allocation. For 27 layers,
256 tokens and 1,152 bytes per row a scratch buffer uses 7.59375 MiB.
One H2D copies each received extent, then a kernel scatters the extent
to the destination layers and slots. Work on a given stream is ordered.
Two streams can overlap copies and kernels on distinct scratch buffers.
The HIP implementation preserves cached rows and handles byte ranges
that split rows. The normal aligned path uses 16-byte vector accesses.

The `hip_mla_bench` executable times the actual transfer planner, H2D and
scatter through stream synchronization. It compares contiguous pages
with reversed 16-token pages using entire blocks and 1 MiB chunks. Each
round drains after eight blocks, repeated four times. All modes verify
the same destination bytes before timing. The benchmark runs all six
mode orderings twice and reports per-round CSV. The raw `hip_dma_bench`
executable measures the copy API alone and excludes descriptor planning.

</details>

## Shutdown in an embedded test

In a single-process vLLM 0.18.0 test, the default PyTorch process group
can remain initialized after engine shutdown. This also occurs without
a KV connector. If your test owns the only engine and all distributed
state in that process, close the engine and then clean up in the same
process before it exits.

```python
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

try:
    outputs = llm.generate(prompts, sampling_params)
finally:
    llm.llm_engine.engine_core.shutdown()
    cleanup_dist_env_and_memory()
```

This example uses vLLM internals and assumes
`VLLM_ENABLE_V1_MULTIPROCESSING=0`. A client process cannot destroy
groups owned by a server worker. Leave shared groups under their owner's
control. With SPDK, let the worker process exit before stopping
`ckv-meta` so the DPDK primary stays available during worker teardown.

## Runtime

<details>
<summary>ROCm package versions and implementation notes</summary>

The reference run used Python 3.12, PyTorch 2.9.1+rocm7.2.4.lw.git39497456,
vLLM 0.18.0+rocm700, Triton 3.4.0, transformers 4.57.6 and pybind11 2.13.6.
Those wheels have conflicting dependency pins. Use these versions as a
record of the test. Check dependencies in a fresh
environment before deployment.

* The connector selects `hip.py` from the compiled extension's `BACKEND`
  value. On ROCm, `BACKEND` is `hip` and the PyTorch tensor type
  `DEVICE` remains `cuda`. Rebuild the extension and install the Python
  package together. The HIP adapter accepts both supported stride orders
  for contiguous page-major NHD pools.
* BF16 page-major GQA accepts the physical NHD pool produced by TRITON_ATTN.
  GQA uses two streams. HIP validates MLA ranges and plans batch transfers
  in its own backend. CUDA, HIP and Ascend each provide their own runtime
  implementation. The build selects one backend and its device headers.
* Snapshot gathering uses device copies. On failure the worker drains the
  stream before releasing staging buffers. It never replays a partial batch.
* HIP 7.2 does not implement batch copy attributes. The HIP adapter passes
  zero attributes and a failure index. The runtime processes the descriptors
  individually. See the [ROCm implementation](https://github.com/ROCm/rocm-systems/blob/rocm-7.2.4/projects/clr/hipamd/src/hip_memory.cpp#L2586-L2620).
* The HIP test uses real GPU memory. The benchmark verifies the transfer
  before timing 12 batch DMA rounds on registered host memory. It measures
  time through stream synchronization, with eight blocks per drain. It excludes
  storage, allocation, descriptor construction, and inference.

</details>
