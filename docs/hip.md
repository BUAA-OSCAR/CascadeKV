# AMD HIP backend

HIP supports io_uring and SPDK. Select one storage backend at build time.
Earlier integration tests used a single Instinct MI210 (gfx90a), BF16, TP=1, with
16-token pages. With eager vLLM 0.18.0 we tested Qwen2.5-14B (GQA)
and DeepSeek-V2-Lite (MLA) on io_uring and SPDK. Each test wrote the
cache on MI210, stopped vLLM and the metadata service, and reopened
the pool in new processes. The tests covered prefixes of 512, 1,024,
2,048 and 32,768 tokens. Multi-GPU HIP has not been validated.

### Reopen an MI210 pool on A100

At TP=1 the A100 worker also restored all four prefixes written by MI210
for both models on both backends. These checks used BF16, 16-token pages,
and the same logical KV layout. Keep the model path, revision, weights,
namespace, hash seed and block geometry identical. For MLA also keep
`max_num_batched_tokens` fixed. Stop both the writer and the metadata
service before opening the pool with the other build.

Give each accelerator its own configuration directory so it can use
its own offline measurements. Point both profiles at the same existing pool.
Disable vLLM's local prefix cache
for this check and compare the trace's physical read bytes with the full
expected KV size. A cold prefill can differ from a cached run in BF16.
For a discrepancy, compare with vLLM's own prefix cache on the same GPU.

## Install in a separate prefix

Use a Linux host with access to /dev/kfd and the render node, the ROCm
7.2.4 SDK including its HIP compiler, Python development headers, CMake
3.22+, a C++17 compiler, pkg-config and json-c. The default io_uring
installation also needs zlib and liburing development files. Start in a dedicated ROCm virtual environment containing pybind11
and a compatible ROCm build of PyTorch and vLLM. The installer checks
PyTorch, builds the extension, metadata service, calibrator and
[offline pool tools](pool.md), then verifies imports. It requires a new absolute prefix and leaves the
interpreter's site-packages unchanged.

    export ROCM_PATH=/opt/rocm-7.2.4
    export PYTHON="$(command -v python)"
    export PYTORCH_ROCM_ARCH=gfx90a
    export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
    export CKV_PREFIX="$PWD/build-mi210"
    bash cascadekv-core/runtime/hip/install.sh "$CKV_PREFIX"
    export PYTHONPATH="$CKV_PREFIX:${PYTHONPATH:-}"
    export PATH="$CKV_PREFIX/bin:$PATH"

For a private liburing prefix add its library directory to LD_LIBRARY_PATH
and pass -DURING_INCLUDE=/absolute/include and -DURING_LIBRARY=/absolute/lib/liburing.so
after the prefix. Set JOBS to cap parallel compilation. For a wheel build
from an already prepared environment, pass -DCASCADEKV_HIP=ON,
-DCKV_STORAGE_BACKEND=io_uring, -DCMAKE_HIP_ARCHITECTURES=gfx90a and the
ROCm compiler and prefix settings from install.sh through CMAKE_ARGS.

## SPDK installation

Use the [SPDK build instructions](spdk.md#1-build-and-install) to build
the pinned SPDK libraries and export `SPDK_ROOT` and `LD_LIBRARY_PATH`.
Start in the ROCm environment above and use a separate prefix. The HIP
installer defaults to io_uring when the storage option is omitted.

    export CKV_PREFIX="$PWD/build-mi210-spdk"
    bash cascadekv-core/runtime/hip/install.sh "$CKV_PREFIX" -DCKV_STORAGE_BACKEND=spdk
    export PYTHONPATH="$CKV_PREFIX:${PYTHONPATH:-}"
    export PATH="$CKV_PREFIX/bin:$PATH"

Use the same build for the metadata service and the worker. Only the
worker and offline calibrator need a visible GPU. Follow the
[SPDK setup](spdk.md#2-configure-the-cache) for huge pages, PCI binding
and a dedicated namespace. Reopen the existing [named pool](pool.md#prepare-a-named-spdk-store)
by name. Creating a Blobstore can overwrite data. For Qwen, replace
`CUDA_VISIBLE_DEVICES=0` with `ROCR_VISIBLE_DEVICES=0` and pass
`--attention-backend TRITON_ATTN` to vLLM. For DeepSeek use `TRITON_MLA`.

With an idle MI210, run the in-memory checks before binding an SSD.
The portable GPU executable only uses GPU and host memory.

    ctest --test-dir "$CKV_PREFIX/build" --output-on-failure
    "$CKV_PREFIX/build/spdk_portable_gpu_test"

The portable test checks all 16 GQA writer/reader TP combinations with
one physical GPU, plus MLA scatter and batch DMA. For an opt-in NVMe
round trip, see [SPDK verification](spdk.md#verify).

## Device selection

On mixed hosts, set visibility in the ROCm subprocess only. Do not change
the system ROCm link or add these exports to a CUDA login profile.

    unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
    export ROCR_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
    export VLLM_ROCM_USE_AITER=0
    "$PYTHON" -c 'import torch; assert torch.version.hip and torch.cuda.device_count()==1; print(torch.cuda.get_device_properties(0))'
    "$PYTHON" -c 'from vllm.platforms import current_platform as p; print(p); assert p.is_rocm()'

If vLLM detects NVIDIA as well and cannot select ROCm, the optional
entry point in cascadekv-core/runtime/hip/rocm-select registers vLLM's
own ROCm platform selector. Install it only in the dedicated vLLM 0.18
ROCm environment and repeat the platform check. Do not install two
selectors for the same platform.

    "$PYTHON" -m pip install --no-deps --no-build-isolation ./cascadekv-core/runtime/hip/rocm-select

The reference run used Python 3.12, PyTorch 2.9.1+rocm7.2.4.lw.git39497456,
vLLM 0.18.0+rocm700, Triton 3.4.0, transformers 4.57.6 and pybind11 2.13.6.
Those wheels have conflicting dependency pins. Use these versions as a
record of the test. Check dependencies in a fresh
environment before deployment.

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

## Offline calibration and verification

Both backends read an optional `calibration.json` beside the I/O profile.
The service never probes the accelerator on startup. With no calibration
file, the chunk size is the smaller of 1 MiB and one KV block.
To tune the chunk size, stop the service and workers, select an idle GPU
and follow the [offline calibration instructions](configuration.md#offline-calibration).
The io_uring tool writes a private temporary file. SPDK requires exclusive
access to an existing named pool and may write scratch data in an empty pool.

    ROCR_VISIBLE_DEVICES=0 ckv-calibrate io.json --gpu 0 > calibration.json.tmp &&
        mv calibration.json.tmp calibration.json
    ckv-meta io.json /tmp/ckv-mi210.sock

Run these checks in a separate shell with the matching prefix and ROCm environment.

    ctest --test-dir "$CKV_PREFIX/build" --output-on-failure
    "$PYTHON" tests/connector/test_device_adapter.py -v
    "$CKV_PREFIX/build/hip_dma_bench"
    "$CKV_PREFIX/build/hip_mla_bench"

For io_uring, add `-DCKV_TEST_REAL_GPU=ON` to the installer command
to register the CUDA/HIP device tests. Set `TMPDIR` to a short writable
path on a local filesystem supporting direct I/O. Use an idle device.
The tests create private temporary pools and require no model weights.

    ctest --test-dir "$CKV_PREFIX/build" -R '^uring_gpu_' --output-on-failure

The offline case loads the measurements before calling
`fork()` and runs the worker in the child without `exec()`. The portable
test runs logical ranks sequentially on one device by default. It checks
that an occupied MLA window refuses a second key until the slot is released.

    "$PYTHON" benchmarks/long_doc_qa/run.py --model deepseek --system cascadekv --rocm --dry-run

See [Long Doc QA](../benchmarks/long_doc_qa/README.md) for the full online
run, SSD accounting, memory controller and disk capacity requirements.

## Benchmarks

Use [the shared launcher](../benchmarks/README.md#run-on-amd-gpus) with
`--rocm` for offline inference and ShareGPT, or the
[Long Doc QA runner](../benchmarks/long_doc_qa/README.md#mi210).
Only TP=1 has been validated on physical AMD hardware.

## Runtime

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

## MLA restore on HIP

The HIP worker reads the restore mode from the I/O profile at startup.
Keep that file unchanged while the service and workers start. Omit both
mode fields to use the device default. MI210 selects one scatter stream with queue depth 8.
The HIP runtime recognizes the board by its device name or PCI product name.
Other boards and unknown names request batch DMA by default. Explicit settings
take precedence. GQA keeps its two-stream path.

| Mode | mla_batch_dma | hip_mla_scatter_streams | Queue depth per stream |
| --- | --- | --- | --- |
| Batch DMA | true | 0 | 8 |
| Single-stream scatter | false | 1 | 8 |
| Pipelined scatter | false | 2 | 4 |

Setting only `mla_batch_dma=false` selects single-stream scatter.
An old profile with `false` and a stream count of `0` also selects this
path. A positive stream count conflicts with an explicit batch request.
An unsupported batch DMA startup probe falls back to one scatter stream.
Errors after submitting a live batch stop the transfer to avoid replaying
partial writes.

Each scatter stream owns a full-block scratch allocation. For 27 layers,
256 tokens and 1,152 bytes per row a scratch buffer uses 7.59375 MiB.
One H2D copies each received extent, then a kernel scatters the extent
to the destination layers and slots. Work on a given stream is ordered.
Two streams can overlap copies and kernels on distinct scratch buffers.
The HIP implementation preserves cached rows and handles byte ranges
that split rows. The normal aligned path uses 16-byte vector accesses.

The hip_mla_bench executable times the actual transfer planner, H2D and
scatter through stream synchronization. It compares contiguous pages
with reversed 16-token pages using entire blocks and 1 MiB chunks. Each
round drains after eight blocks, repeated four times. All modes verify
the same destination bytes before timing. The benchmark runs all six
mode orderings twice and reports per-round CSV. The raw hip_dma_bench
executable measures the copy API alone and excludes descriptor planning.
