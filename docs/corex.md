# CascadeKV on Iluvatar BI-V150

This path was tested with two 32 GiB devices, COREX 4.4.0, driver 4.4.100,
the vendor builds of PyTorch 2.7.1 and vLLM 0.11.2, and Qwen3-14B BF16.
Keep the vendor Python packages in that environment. Installing the generic
vLLM extra would replace the vendor build. Use Linux with a mounted local
filesystem supporting O_DIRECT. The test writes a dedicated file pool.

## Runtime isolation

`CASCADEKV_COREX=ON` selects [runtime/corex](../cascadekv-core/runtime/corex).
This backend uses the COREX SDK's CUDA-compatible entry points and its own
device API, transfer queues, DMA plans and kernels. The build does not
compile or include files from `runtime/cuda`. Keep the SDK capability
probe and kernel build rules in `corex/configure.cmake` and `corex/build.cmake`.
The Linux 5.4 storage option `CKV_URING_LEGACY` is independent of the
accelerator selection.

## Build

Start in the repository root. Install the same C++ and Python build dependencies
as the [io_uring build](io_uring.md), using the COREX SDK in place of the
NVIDIA toolkit. The default SDK path is /usr/local/corex and the default
device target is ivcore11. Set COREX_ROOT and COREX_ARCH in CMake to override.

```bash
b="$PWD/build/corex"
cmake -S . -B "$b" -DCMAKE_BUILD_TYPE=Release \
  -DCASCADEKV_COREX=ON -DCKV_STORAGE_BACKEND=io_uring \
  -DCKV_URING_LEGACY=ON -DCASCADEKV_PYTHON=ON \
  -DBUILD_TESTING=ON -DCKV_TEST_REAL_GPU=ON
cmake --build "$b" -j8
cmake --install "$b" --prefix "$b/install"
cp cascadekv-connector/cascadekv/*.py "$b/install/cascadekv/"
export PATH="$b/install/bin:$PATH"
export PYTHONPATH="$b/install${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$b/install/cascadekv:${COREX_ROOT:-/usr/local/corex}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES=0,1 IX_VISIBLE_DEVICES=0,1
export PYTHONHASHSEED=42 VLLM_WORKER_MULTIPROC_METHOD=spawn
```

Linux 5.4 on the test host rejects CQSIZE and non-vectored READ/WRITE.
CKV_URING_LEGACY uses default completion queue sizing and one iovec per
in-flight operation, including offline calibration. On recent kernels leave
this option off. Containers need access to both GPUs, the matching driver
libraries, io_uring syscalls, sufficient locked memory and shared memory.
The test container used a 64 GiB shared memory limit.

## Check TP=2 SSD reuse

Start with a new pool and output directory. Use the io section of
[the TP=2 example](../examples/qwen2.5-14b/benchmark-tp2.json) as io.json.
Use absolute paths for model_config and storage_path. Set ranks to 2,
capacity_gib to 46 (under 50 decimal GB), read_qd to 32 and read_priority
to true. Pick three distinct available CPU IDs for cores and snapshot_core.
Omitting staging_gib gives the two workers a combined 40 GiB host budget.
Update [connector.json](../examples/qwen2.5-14b/connector.json) with
the actual io_config and metadata_socket paths and a Qwen3-specific
cache_namespace. Keep the namespace, seed, physical KV layout and TP fixed.

Run the metadata service in a separate terminal with the same environment.
For example, with conf pointing to the configuration directory, run
`ckv-meta "$conf/io.json" "$conf/meta.sock"`. Wait for the ready message.

```bash
python3 examples/verify_corex.py "$MODEL" --connector "$conf/connector.json" \
  --phase reference --out "$conf/check"
python3 examples/verify_corex.py "$MODEL" --connector "$conf/connector.json" \
  --phase write --out "$conf/check"
# Stop ckv-meta cleanly, restart it on the same pool and wait for readiness.
python3 examples/verify_corex.py "$MODEL" --connector "$conf/connector.json" \
  --phase read --out "$conf/check"
```

The reference phase runs native vLLM without CascadeKV, first with cold
prefill and then with GPU prefix hits. BF16 prefill and cached decode can
rank near-tied logits differently. Check writes against native cold prefill
and restored outputs against native prefix hits, with exact token equality.
The script also reports whether cold and cached output are identical. Each rank
writes six 20 MiB blocks for 513- and 1025-token prompts. After restart,
the requests should reuse 512 and 1024 tokens, with 120 MiB of SSD reads
per rank and no host staging hits. To repeat the read, use a new output
directory containing the original native.json and tokens.json.

The COREX 4.4 FlashAttention fork passes a cache dictionary and scale
buffers as a pair. BF16 K and V planes are contiguous in [block, head,
token, dim] order. Only same-TP, page-aligned prefix reuse is supported
for this layout. The cache fingerprint includes the backend layout and TP.
COREX 4.4 lacks the batch API. The MLA probe keeps
the scatter fallback. The verified model here uses GQA.


## Per-layer page transfers

These settings apply to COREX SeparateKV workers. The defaults select
the transfer path without changing the on-disk layout or fingerprint.

For Qwen3-14B with TP=2, each rank stores four KV heads. A 16-token
BF16 page occupies 16 KiB in each layer's K or V tensor. A 1 MiB chunk
therefore spans 64 separate destinations. Staging lets the worker issue
one H2D copy and scatter the data from GPU scratch into those tensors.

| io.json key | Default | Effect |
| --- | --- | --- |
| corex_restore | "auto" | Use a probed batch API when available, otherwise choose by span size and count. |
| corex_gather | true | Gather one 256-token snapshot into the existing GPU ring with one kernel. Set false for ordered D2D copies. |

The build checks the COREX batch API signature and linkage. On a supporting
SDK, auto probes two disjoint pinned H2D copies once on the worker stream.
Unsupported API results select the fallback before any KV transfer. An
in-flight job with an error is never replayed.

The non-batch policy uses the size of one K or V page in a single layer
(page tokens times local KV heads times head dimension times element bytes).
For pages up to 128 KiB and a live range of at least eight such spans,
auto uses a single contiguous H2D followed by an SM scatter. Smaller
requests and larger pages use ordered DMA. The decision is per chunk
after trimming skipped pages. Each restore stream reserves one full local
KV block of GPU scratch when staged scatter is possible, even if individual
chunks are too small to use it. With two streams and 256 tokens per block,
this costs 40 MiB per rank for BF16 Qwen3-14B at TP=2 and 20 MiB per rank
for BF16 Qwen2.5-72B at TP=8. DMA-only paths need no scratch.
Set `corex_restore` to `"dma"` for ordered copies
or `"staged"` for a contiguous H2D copy followed by a scatter kernel.
The SeparateKV kernel map holds 256 addresses for up to 128 layers.
For example, Qwen2.5-72B at TP=8 uses 160 addresses per rank for 80 layers.
Above 128 layers or with unaligned plane bases, both restore and snapshot
use ordered DMA even if staged restore or SM gather was requested. Existing
same-TP and whole-page skip restrictions still apply.

### Microbenchmark

Build with BUILD_TESTING=ON. Run each device on an otherwise idle host
with the environment from the build section.

```bash
"$b/corex_planes_bench" 0 > gpu0.csv
"$b/corex_planes_bench" 1 > gpu1.csv
```

The executable checks the permutations and byte ranges before reporting
times. It also checks 80 and 128 layers against a byte reference and
verifies DMA fallback at 129 layers using 4 KiB K/V planes per page.
The `q72_` rows compare a 1 MiB restore and a 10 MiB snapshot for one
Qwen2.5-72B TP=8 rank. The remaining sweep uses 40 layers. Both use
synthetic pinned buffers, 16-token pages, one
stream and a permuted physical page map. It varies total transfer size
and plane size independently. Per mode it warms up five times and times
31 individual calls with a host clock, synchronizing after each transfer.
submit_us is host enqueue time. median_us and p95_us include stream
synchronization. The calls column counts copy and kernel commands.
Throughput counts useful payload once. Gather time excludes the
following D2H. These measurements
exclude io_uring, model computation and concurrency with attention.

Example on BI-V150 GPU 0, COREX 4.4.0, 16 KiB per K/V page. A 1 MiB
restore took 221.7 us for 64 copies and 64.7 us for staged scatter.
A 20 MiB snapshot took 1919.5 us for 1280 D2D copies and 112.4 us for
one gather. These cutoffs are heuristics
for this SDK and hardware. Remeasure on other devices.
