# CascadeKV io_uring backend

The default build uses SPDK. Select the file backend at configure time
and use a separate build tree. The file build requires Linux with io_uring,
liburing, json-c, zlib, the normal CascadeKV accelerator toolchain and, for
the Python connector, pybind11. It does not load SPDK or require VFIO, root,
huge pages or controller rebinding.

For Figure 8 vLLM benchmarks, choose [Qwen2.5-14B](../examples/qwen2.5-14b-tp1-uring/README.md)
or [DeepSeek-V2-Lite-16B](../examples/deepseek-v2-lite-tp1-uring/README.md).
All commands below run from the repository root.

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

## KV block size and chunk selection

**Run [offline calibration](#offline-calibration-recommended) before creating
a pool.** Supply the resulting JSON to skip all measurements at startup.
The CUDA io_uring backend uses the paper formula. If a new pool has no
measurements, `ckv-meta` runs the same tool automatically before publishing
the socket. Reuse calibrated benchmark JSON across runs that create fresh pools. Only a smaller block or final piece transfers
fewer bytes than the selected chunk size.

The selected size is part of the checkpoint identity. Use a fresh pool
if the size changes. Retain the previous binary and configuration to
reopen old snapshots. SPDK sizing and snapshots are unchanged.

Set `block_bytes` to one rank's physical KV payload for 256 tokens. A vLLM
page of 16 tokens means 16 pages per CascadeKV block. For uniform CUDA
layouts, let L count the registered layers and E be the KV element size
in bytes. Use the actual local tensor dimensions from the vLLM worker.

- Cross-layer GQA/MHA uses `256 * L * 2 * local_kv_heads * head_dim * E`.
  Count KV heads after sharding or replication. K and V account for the 2.
- MLA uses `256 * L * cached_dim * E`. For DeepSeek-V2-Lite the compressed
  vector includes the RoPE component, giving 512 + 64 = 576 elements.
  Each rank in the tested layout holds the full vector.

| BF16 payload per rank | TP=1 | TP=2 |
| --- | ---: | ---: |
| Qwen2.5-14B | 48 MiB | 24 MiB |
| Qwen3-30B-A3B | 24 MiB | 12 MiB |
| DeepSeek-V2-Lite | 7776 KiB | 7776 KiB |

See the [AE TP=2 settings](../AE/prefill_backends.py). The calibrator
reads `block_bytes` without loading a model. At startup the CUDA adapter
registers actual pool shapes and element sizes. The worker checks the
computed payload against the profile and logs `block=`, `chunk=`, `parts=`
and `read_qd=`. A mismatch reports expected and configured bytes.

## Offline calibration (recommended)

Use the installed `ckv-calibrate` from the build above on an idle host.
Set the input's absolute storage path to the actual test filesystem. For
the benchmark, set `scratch_mount` and optionally `scratch_subdir` to an
existing writable directory. For an I/O profile, the tool uses
`storage_path` or its existing parent. Check the mount first. Run on the
same CPU, NUMA node and visible GPU as the intended worker.

```bash
b=build/uring
"$b/install/bin/ckv-calibrate" /path/to/io.json --gpu 0 --rounds 5 > "$b/io.calibrated.json"
```

Choose a new output path and check the exit status before using it.
The tool writes a copy of the input with a complete `chunk_sizing` object
to stdout and diagnostics to stderr. For a benchmark JSON the measurements
go under `io.chunk_sizing`. Pass that file to the launcher with `--config`.
For a persistent pool, give the service and connector the same calibrated
I/O profile. See [Persistent pools](#persistent-pools).

The probe uses one reader at `read_qd` (default 32), one visible GPU
(default ordinal 0), up to 256 MiB pinned memory and a temporary 256 MiB
direct I/O file. It does not start vLLM, allocate a KV pool or open a raw
device. Initialization, prewrite, sync and I/O drain time depend on the
host. The short scan targets about two seconds on fast NVMe hosts.

The tool alternates ascending and descending scans. For each I/O size
it averages aggregate read bandwidth across five rounds, then derives
the qualifying range from those means. Change
the offline scan count with `--rounds N` (1 to 50). The H2D and control
estimates each use seven samples independent of this flag.

### Automatic calibration on first startup

1. If the pool has a saved `storage_path/calibration.json`, the service
   and workers use that record. Keep it with the pool. A corrupt or
   incompatible record stops startup.
2. Otherwise, a complete `chunk_sizing` in the supplied JSON skips the
   probe, even with `--auto-calibrate`. Keep supplying that JSON on reopen.
   Partial or invalid measurements are rejected. Rerun the offline tool.
3. With no measurements (omitted, empty or method-only `chunk_sizing`),
   a new CUDA io_uring pool automatically runs the adjacent `ckv-calibrate`
   under the pool lock. The child uses the first I/O CPU, visible GPU 0
   and the service memory policy. Keep the device and mount idle. The
   service waits for the child to exit and saves the result atomically
   in the pool. It leaves the input JSON unchanged. Workers never probe.

The service logs the trigger, GPU, CPU, scan progress, mean bandwidths,
qualifying range, selected size, elapsed time and reuse decisions to stderr.
A failed probe stops startup. To skip calibration and deliberately use
the 1 MiB fallback, omit the measurements and set `"auto_calibrate": false`
inside the I/O profile (`io` in benchmark JSON). The CLI flag
`--auto-calibrate` can re-enable the missing-profile probe. Existing pools
without a saved record never trigger a probe. Reopen them using the original
profile. Builds without the CUDA tool retain the fallback for missing inputs.

### Paper model

New probes populate seven numeric fields inside `chunk_sizing`. The tool
also includes the optional `"method":"paper"` for clarity. The old
`seq_kib` field is unsupported. Missing individual values are errors.

| Field | Meaning and offline estimator |
| --- | --- |
| `ssd_gib_s` | Aggregate SSD-to-host rate. Peak of the per-size arithmetic means from sequential O_DIRECT io_uring reads after writing nonzero data and syncing. |
| `h2d_gib_s` | Pinned host-to-device rate. Arithmetic mean of seven CUDA event samples of 16 copies of 4 MiB after warmup. |
| `control_us` | Estimated software time per chunk. Sum of mean thread CPU times for read submission and completion handling, and CUDA copy submission, corrected for timer cost. |
| `dseq_kib` | Lower endpoint of the qualifying range in KiB per SSD. |
| `dseq_max_kib` | Upper endpoint in KiB per SSD. Both endpoints are inclusive. |
| `ssd_count` | Number of members from sysfs. One direct SSD or an equal-size Linux MD RAID0 is supported. |
| `stripe_kib` | MD chunk size per member, or 4 KiB alignment for a single SSD. |

For section 5.2, convert GiB/s to bytes/s and microseconds to seconds.
With Db equal to the per-rank `block_bytes`, compute

```text
Bmax = max(Bs2h, Bh2d)
Dstar = sqrt(Db * Tctrl * Bmax)     (6)
Dmin = Dseq * Nssd                  (7)
Dc = max(Dstar, Dmin)               (8)
```

The io_uring extension also enforces an upper bound. The scanner starts at
the size with the highest mean aggregate bandwidth, choosing the smaller
size on a tie. It extends the range in both directions while each adjacent
size reaches at least 95% of the peak by default. A size beyond a dip
cannot extend the range.

For N members the aggregate bounds in KiB are N times `dseq_kib` and
N times `dseq_max_kib`. Both per-member endpoints must be powers of two
times `stripe_kib`. Only tested sizes in this interval are candidates.
Choose the size C minimizing the variable terms of Eq. 5,
`C/Bmax + Db*Tctrl/C`, breaking ties toward smaller transfers. The log
shows the original equations, the qualifying range and the final choice.
There is no block/32 constraint. A smaller block or last piece transfers
its exact bytes without padding.

For example, with two SSDs and 128 KiB stripes, per-member bounds of
256 and 512 KiB admit only 512 and 1024 KiB transfers. A 3640 KiB
theoretical optimum then selects 1024 KiB. The upper bound describes
this calibration at its QD and threshold. It can vary across runs.
Reuse the measured profile to reproduce the selection.
Six-field profiles and saved pool records without `dseq_max_kib`
retain their original rounding so old pools reopen unchanged. To apply
a new scan to existing data, use a separate fresh pool.

### Measurement assumptions

The paper does not fix a saturation threshold or a control microbenchmark.
The scan doubles the total read size from one full stripe up to the smaller
of 8 MiB and 256 MiB divided by QD. Throughput is the number of bytes
successfully read by the probe divided by elapsed time through the final
completion. No block I/O counters are needed, even with member
`queue/iostats` disabled. The tool still checks the RAID geometry in sysfs.
It cannot detect an imbalance between members. Dseq is the aggregate
qualifying I/O size divided by the member count at the tested QD.
It cannot resolve sizes below a stripe unit or measure isolated drive
performance. No claim is made about instantaneous controller queue depth.

The control probe uses one full stripe by default to keep the amount of
page mapping work fixed across runs. Override with `--control-kib N` to
match another reference size (4 KiB aligned, within the scan limit).
It times one submission per read, excludes empty polling and DMA waits,
and does not capture worker batching, MLA kernels or vLLM scheduling.
The control and bandwidth probes are separate. The model assumes constant
per-chunk overhead. Near a rounding boundary small measurement differences
can change the selection. Retain the measured profile for repeatability.
For a new device, NUMA placement or workload QD, recalibrate in a fresh pool.

## Persistent pools

Start one metadata service per pool. Set `io_config` and `metadata_socket`
in the connector to the absolute paths of the calibrated profile and socket.
Keep the socket outside the pool. Wait for the ready message before starting
workers. Change `cache_namespace` when model weights or the KV layout change.
Stop the workers before gracefully terminating the service.

```bash
"$b/install/bin/ckv-meta" "$b/io.calibrated.json" /absolute/path/to/metadata.sock
```

### Storage layout

The same io_uring build works on ext4, XFS, F2FS and Btrfs. Set `storage_path`
to a dedicated pool directory on the target mount. For Figure 8 benchmarks,
set `scratch_mount` and optionally `scratch_subdir`. No filesystem selector
is needed. All four filesystems were tested with 4 KiB I/O alignment on Linux 6.8
over a two-SSD MD RAID0. Automatic calibration also checks the underlying
[device layout](#offline-calibration-recommended).

On F2FS, the DeepSeek-V2-Lite TP=1 benchmark ran with adaptive allocation,
background garbage collection and discard enabled. The same setup passed
the file I/O and recovery tests and reused the saved calibration after a
restart. Calibrate a fresh pool on the target mount because the selected
chunk size can vary across filesystems.

On Btrfs, keep the default data copy-on-write and checksums enabled.
The DeepSeek-V2-Lite TP=1 benchmark ran with both enabled. Offline and
first-start calibration support Btrfs on a single block device, including
a Linux MD RAID0 volume. The probe resolves the filesystem UUID through
`/sys/fs/btrfs/<uuid>/devices` before inspecting the underlying device.
Make that directory visible to the calibrator. Native multi-device Btrfs
layouts are unsupported by the probe.

Check that the target accepts 4 KiB-aligned direct I/O, including the final
partial chunk. The pool checks direct I/O alignment with `STATX_DIOALIGN`
when available and probes a 4 KiB direct read. Use the [verification
steps](#verify) with `TMPDIR` on the target filesystem to exercise writes,
snapshots and recovery before deploying a new storage configuration.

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
- Filesystem extents and kernel limits can further split an I/O.
- Data files and staging share the same packed layout. With a 512 KiB
  chunk and QD 32, a 7776 KiB block uses 15 full SQEs and one 96 KiB
  SQE. Each completion is checked against the submitted length.
- Packed pools use the uring-v2 checkpoint identity. Use a fresh directory
  for this format. Old padded snapshots are rejected and never migrated in place.

### I/O scheduling

- One ring per worker uses 128 SQ entries and 256 CQ entries. `read_qd`
  caps combined in-flight data SQEs per worker. With TP=1 this is the
  application depth. The default is 32.
- In Full mode, the optional integer `kbudget_mib` in the I/O profile
  (`io.kbudget_mib` in benchmark JSON) limits bytes per rank from SSD read
  submission through GPU completion across all requests. Omit it or set it
  to 0 for no byte limit. Set it to 96 for the previous behavior. A positive
  limit must fit at least one chunk. This does not change the staging pool,
  `read_qd`, file layout or checkpoint compatibility.
- `mla_restore_high_priority` is an optional boolean in the I/O profile
  (`io.mla_restore_high_priority` in benchmark JSON). It defaults to `false`.
  Set it to `true` to request the highest priority supported by the current
  CUDA device for both MLA restore streams. Each stream orders H2D copies
  and ScatterRows kernels. CUDA uses priority as a scheduling hint for
  pending kernels. It does not guarantee preemption or faster DMA. The
  worker logs the effective priority per stream when enabled. The setting
  leaves non-MLA restores, D2H snapshots and SSD scheduling unchanged.
- Software priority reserves up to one aged write or four high-water
  writes while reads are pending. Hardware WRR, SQPOLL, IOPOLL and fixed
  buffers are not required. Replicated MLA is currently unsupported.

### Checkpoints and recovery

A worker flush drains pending transfers. Periodic checkpoints and graceful
metadata shutdown make changes durable. The checkpointer syncs dirty data,
invalidates the inactive index copy, syncs its new payload, then syncs the
checksummed generation header. It retains retired extents until both
generations omit them. Recovery validates both images and refreshes the
older copy before releasing space. A crash can lose uncheckpointed KV.
The two index copies cannot protect KV data against media loss.

## Verify

Choose a writable scratch mount supporting Linux direct I/O, file
preallocation and directory fsync. The first test needs at least 2 GiB free.
Each test creates a disposable subdirectory. The worker test includes a
forced stop of its own temporary metadata process after all workers leave.

```bash
export TMPDIR=/path/to/writable/scratch
ctest --test-dir "$b" --output-on-failure
# Optional, with a free GPU
python3 tests/uring_worker.py "$b/ckv-meta" "$b/uring_gpu_test" auto
python3 tests/uring_vllm.py /path/to/Qwen2.5-14B "$b/ckv-meta" "$TMPDIR"
```

CTest exercises real O_DIRECT files, boundary offsets, 48 MiB, 47 MiB
and 7776 KiB blocks, exact tail transfers, short reads, CQE aggregation, read priority, a truncated
snapshot, two invalid snapshots, and a host CUDA shim for the full Worker.
The optional GPU test runs that Worker against CUDA instead. The vLLM smoke
test uses an offline BF16 model, TP=1, a fixed seed, no parameter offload and
the full pipeline. It evicts the two initial shared staging entries, clears
the engine prefix cache, checks the 512-token hit and the generated token,
then requires 96 storage reads of 1 MiB in the native trace.
