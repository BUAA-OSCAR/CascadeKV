# Copy a KV cache between io_uring and SPDK

Use `ckv-pool` to copy the last committed snapshot and its KV blocks
between a file pool and an SPDK Blobstore. The source stays intact.
The copy runs offline without loading model weights or running inference.

## Before copying

1. Wait for a completed snapshot. Stop vLLM workers and `ckv-meta` on
   both sides. Keep them stopped until verification finishes.
2. Prepare two **service profiles** (`io.json`), one for each backend.
   Use the source pool's actual settings. On the destination, choose
   the same model and KV layout, and provide enough capacity for all
   committed blocks plus the eviction reserve. The TP counts may differ
   for supported layouts. Keep the model configuration file accessible.
3. Use separate storage for the source and destination. To repurpose the
   same SSD, first make and verify a copy on another device. Keep that
   copy until you have verified the final pool.

The tool uses the same dependencies and device permissions as the
[io_uring](io_uring.md#1-build-and-install) and
[SPDK](spdk.md#1-build-and-install) builds. In a shell with both sets of
dependencies available, build both helpers from the same revision.

```bash
cmake -S . -B build/uring -DCKV_STORAGE_BACKEND=io_uring
cmake --build build/uring --target ckv-pool-io_uring -j4
cmake -S . -B build/spdk -DCKV_STORAGE_BACKEND=spdk
cmake --build build/spdk --target ckv-pool-spdk -j4
pool=(build/uring/ckv-pool --peer-dir "$PWD/build/spdk")
```

Run the following commands from the repository root in the same Bash
session. If both helpers are installed beside the launcher, use
`pool=(ckv-pool)` instead.

## From files to SPDK

Set the two paths to your service profiles. Preview the committed block
count and data size before touching the destination.

```bash
files=/path/to/files/io.json
raw=/path/to/spdk/io.json
"${pool[@]}" info --config "$files"
"${pool[@]}" copy --src "$files" --dst "$raw" --dry-run
```

The preview checks the source index, layout and configured capacity.
It does not open the target or check physical space, permissions or
whether the target is empty.

> [!WARNING]
> Only initialize a dedicated, disposable NVMe range. Check every PCI
> address and offset in the SPDK profile. Creation can destroy data,
> including a filesystem. Skip creation if you already have an unused
> Blobstore prepared by this tool. Never run creation on the source.

```bash
"${pool[@]}" create --config "$raw" --create-blobstore
```

Copy and verify using separate invocations so verification reopens both pools.

```bash
"${pool[@]}" copy --src "$files" --dst "$raw"
"${pool[@]}" verify --src "$files" --dst "$raw"
```

## From SPDK to files

Use a new profile whose `storage_path` points to an empty directory on
a filesystem that supports direct I/O. The copy can create the file pool
itself. Do not point it at the original file pool.

```bash
raw=/path/to/spdk/io.json
restored=/path/to/restored/io.json
"${pool[@]}" info --config "$raw"
"${pool[@]}" copy --src "$raw" --dst "$restored" --dry-run
"${pool[@]}" copy --src "$raw" --dst "$restored"
"${pool[@]}" verify --src "$raw" --dst "$restored"
```

## What to expect

- The tool preserves cache keys, versions, model fingerprint and the
  writer TP of each paged block. It maps blocks to new file offsets or
  blob IDs and writes native destination snapshots. Uncommitted updates
  and unused slots stay behind.
- Copy reads back and compares every written byte before publishing the
  destination index. Verification compares both indexes and their KV
  data. It checks equality, not the correctness of the original KV data.
- If a transfer stops, run `verify` first. If the import marker remains
  and no snapshot was published, rerun the same `copy` from the beginning.
  The tool refuses to merge into an initialized cache or replace a valid
  snapshot. Keep the source if a check fails.
- Use the destination's own CPU placement and staging budget.
  [Recalibrate](configuration.md#offline-calibration) for its storage.
  Start `ckv-meta` normally without creation flags, then start vLLM with
  the same model weights, cache namespace and hashing settings. Repeat
  a cached prompt to confirm a hit before retiring the source.
