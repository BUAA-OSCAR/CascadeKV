# CascadeKV io_uring backend

The default build still uses SPDK. Select the file backend at configure time
and use a separate build tree. The file build requires Linux with io_uring,
liburing, json-c, zlib, the normal CascadeKV accelerator toolchain and, for
the Python connector, pybind11. It does not load SPDK or require VFIO, root,
huge pages or controller rebinding.

## Build

Run from the repository root with CUDA 13 and Python configured. The example
uses an A100. Supply `URING_INCLUDE` and `URING_LIBRARY` to CMake if liburing
is installed in a private prefix.

```bash
b=build/uring
cmake -S . -B "$b" -DCKV_STORAGE_BACKEND=io_uring \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release \
  -DCASCADEKV_VLLM=ON -DBUILD_TESTING=ON
cmake --build "$b" -j4
cmake --install "$b" --prefix "$PWD/$b/install"
cp cascadekv-connector/cascadekv/*.py "$b/install/cascadekv/"
export PYTHONPATH="$PWD/$b/install"
export PYTHONHASHSEED=0
```

## Verify

Choose a writable scratch mount supporting Linux direct I/O, file
preallocation and directory fsync. The first test needs at least 2 GiB free.
Each test creates a disposable subdirectory. The worker test includes a
forced stop of its own temporary metadata process after all workers leave.

```bash
export TMPDIR=/mnt/pm1743
ctest --test-dir "$b" --output-on-failure
# Optional, with a free GPU
python3 tests/uring_worker.py "$b/ckv-meta" "$b/uring_gpu_test"
python3 tests/uring_vllm.py /path/to/Qwen2.5-14B "$b/ckv-meta" "$TMPDIR"
```

CTest exercises real O_DIRECT files, boundary offsets, 48 MiB and padded
47 MiB blocks, short reads, CQE aggregation, read priority, a truncated
snapshot, two invalid snapshots, and a host CUDA shim for the full Worker.
The optional GPU test runs that Worker against CUDA instead. The vLLM smoke
test uses an offline BF16 model, TP=1, a fixed seed, no parameter offload and
the full pipeline. It evicts the two initial shared staging entries, clears
the engine prefix cache, checks the 512-token hit and the generated token,
then requires 48 storage reads of 2 MiB in the native trace.

## Run with persistent data

Copy both JSON examples and edit the absolute paths, CPU IDs and capacity.
The metadata socket must live outside the pool. Use one metadata owner per
pool and start it before the connector. Supply the connector JSON to vLLM as
its KV transfer configuration. Use a new namespace when model weights or KV
layout change. Stop the workers before gracefully terminating the owner.

```bash
"$b/ckv-meta" /absolute/path/to/io.json /absolute/path/to/metadata.sock
```

- Use a dedicated, empty storage directory on the chosen mounted filesystem.
  Verify the mount before starting. Its parent must exist. After initialization,
  reopen the same path with the same physical geometry. An incompatible,
  incomplete or corrupt pool fails closed. No raw NVMe configuration is used.
- Each blob is one preallocated 1 GiB file. Capacity counts KV blocks. For
  48 MiB blocks, 21 fit per file and the example reserves two files. Each
  process currently holds one descriptor per blob. Size the FD limit and
  shared memory accordingly. Shared write staging uses about 1 GiB at this
  geometry, in addition to the worker's private staging.
- The calculated chunk is rounded up to a power of two. A final partial chunk
  is zero-padded in its staging slot. Both reads and writes issue a single SQE
  per physical chunk. Kernel splitting is independent. A block write completes
  once, after every child finishes. The same host pages feed CUDA and direct I/O.
- One ring per worker uses 128 SQ entries and 256 CQ entries. `read_qd`
  caps combined in-flight data SQEs per worker. With TP=1 this is the
  application depth. The example uses 32, 2 MiB chunks and a 96 MiB pipeline
  budget. Software priority reserves up to one aged write or four high-water
  writes while reads are pending. Hardware WRR, SQPOLL, IOPOLL and fixed
  buffers are not required. Replicated MLA is currently unsupported.
- A Worker flush drains transfers. Durability is established by periodic
  checkpoints or a graceful metadata shutdown. The checkpointer syncs dirty
  data before invalidating the inactive copy, syncing its new payload, then
  syncing its checksummed generation header. Retired extents are held until
  both generations omit them. Recovery validates both images and refreshes
  the older copy before releasing space. Uncheckpointed KV may be lost.
  A/B images protect the index, not the underlying KV data against media loss.
