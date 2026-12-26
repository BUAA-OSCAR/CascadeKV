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

CTest exercises real O_DIRECT files, boundary offsets, 48 MiB, 47 MiB
and 7776 KiB blocks, exact tail transfers, short reads, CQE aggregation, read priority, a truncated
snapshot, two invalid snapshots, and a host CUDA shim for the full Worker.
The optional GPU test runs that Worker against CUDA instead. The vLLM smoke
test uses an offline BF16 model, TP=1, a fixed seed, no parameter offload and
the full pipeline. It evicts the two initial shared staging entries, clears
the engine prefix cache, checks the 512-token hit and the generated token,
then requires 48 storage reads of 2 MiB in the native trace.

## Figure 8 vLLM benchmark on one A100

Run from the repository root after the build above. Use the AE vLLM
environment, numactl, and an idle GPU and scratch SSD. The launcher uses
the local .venv if available. CKV_PREFIX selects the installation and
VLLM_PYTHON can select an instrumented vLLM package directory.

~~~bash
ex=examples/qwen2.5-14b-tp1-uring
"$ex/run-vllm.sh" --dry-run
"$ex/run-vllm.sh"
~~~

Use --config /path/to/benchmark.json to change the model root, dedicated
mount, GPU or NUMA placement. Use --output /path/to/new-run for a new
output directory. Preview mode only prints the resolved settings.
The benchmark uses benchmark.json and the connector template. The separate
28-block io.json example is for the small persistent pool below.

The default benchmark preallocates approximately 1 TiB in a unique temporary
directory on /mnt/pm1743. It requires at least 4 GiB additional headroom.
Normal shutdown releases only that temporary pool. No partition, filesystem,
or driver changes are made. It uses BF16, TP=1, zero weight offload, full
KV offload, 22 GiB staging, automatic chunk sizing and read QD 32.
The AE_VLLM_PROMPT_TOKENS override uses 32,768 tokens for this 40 GiB GPU.
The standard AE workload still defaults to 100,000. Both use 30 prompts,
three passes in seeded shuffled order, and 16 generated tokens per request.

Each run writes engine.json, io.json, requests.json, summary.json, logs,
rank-0.bin and bandwidth.json under build/fig8-qwen-tp1/run-* by default.
Bandwidth uses the upstream per-chunk interval unions in GiB/s. The
temporary pool and socket names in these records describe the finished run.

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
- Each full file holds the whole number of contiguous KV blocks that
  brings its size closest to 1 GiB. Ties round up.
  Its size is the number of assigned blocks times the 4 KiB-aligned payload
  size. The last file holds only the remaining blocks. With 48 MiB blocks,
  21 fit per file. With 7776 KiB MLA blocks, 135 fit in 1025.15625 MiB.
  Each worker holds one descriptor per file. Shared write staging uses
  about 1 GiB in addition to the worker's private staging.
- Omit `chunk_sizing.seq_kib` for automatic sizing without a calibration run.
  On profile load, the backend finds the storage filesystem's block device
  and reads its queue limits under `/sys/dev/block`. Partitions use the
  parent queue. The estimate uses the smallest of 1024 KiB, the software and
  hardware transfer limits, and one segment per base page (capped by
  `max_segment_size`). Missing limits are ignored. The estimate rounds down
  to a power of two, with a 4 KiB minimum and 1024 KiB fallback.
  Set `seq_kib` explicitly to override detection or reopen an existing pool
  with its original size. The checkpoint identity includes the chunk size.
- This estimate is a floor for nominal chunk sizing. The pipeline window
  and 32-piece limit can make chunks larger. Filesystem extent boundaries
  and kernel limits can still split I/O.
- Data files and staging share the same packed layout. With a 512 KiB
  estimate and QD 32, a 7776 KiB block uses 15 full SQEs and one 96 KiB
  SQE. Each completion is checked against the submitted length.
- Packed pools use the uring-v2 checkpoint identity. Use a fresh directory
  for this format. Old padded snapshots are rejected and never migrated in place.
- One ring per worker uses 128 SQ entries and 256 CQ entries. `read_qd`
  caps combined in-flight data SQEs per worker. With TP=1 this is the
  application depth. The example uses 32 and 2 MiB chunks.
- In Full mode, the optional integer `kbudget_mib` in the I/O profile
  (`io.kbudget_mib` in benchmark JSON) limits bytes per rank from SSD read
  submission through GPU completion across all requests. Omit it or set it
  to 0 for no byte limit. Set it to 96 for the previous behavior. A positive
  limit must fit at least one chunk. This does not change the staging pool,
  `read_qd`, file layout or checkpoint compatibility.
- Software priority reserves up to one aged write or four high-water
  writes while reads are pending. Hardware WRR, SQPOLL, IOPOLL and fixed
  buffers are not required. Replicated MLA is currently unsupported.
- A Worker flush drains transfers. Durability is established by periodic
  checkpoints or a graceful metadata shutdown. The checkpointer syncs dirty
  data before invalidating the inactive copy, syncing its new payload, then
  syncing its checksummed generation header. Retired extents are held until
  both generations omit them. Recovery validates both images and refreshes
  the older copy before releasing space. Uncheckpointed KV may be lost.
  A/B images protect the index, not the underlying KV data against media loss.

### Two GPUs on a mounted RAID0 filesystem

Use the same build and instrumented vLLM 0.18.0 environment as for TP=1.
Edit a copy of benchmark-tp2.json to select the model root, two GPUs, two
I/O cores and a separate snapshot core on the desired NUMA node. Set
scratch_subdir to an existing writable directory relative to scratch_mount.
The runner creates a temporary pool there and removes it on exit.
Each rank uses 25 GiB of staging and about 512 GiB of disk space.
The workload uses 90 requests with 100,000 prompt tokens and 16 output tokens.

~~~bash
e=examples/qwen2.5-14b-tp1-uring
bash "$e/run-vllm.sh" --config "$e/benchmark-tp2.json" --dry-run
bash "$e/run-vllm.sh" --config "$e/benchmark-tp2.json"
~~~
