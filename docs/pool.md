# Manage KV cache pools offline

Copy saved prefixes between io_uring files and SPDK blobs without running
the model again. On SPDK, a **store** owns a range of one or more devices.
A **pool** holds the cache for one model. Several pools can share a store,
but only one service can use the device set at a time.

| Task | Start here |
| --- | --- |
| Keep several models on the same SPDK devices | [Prepare a named store](#prepare-a-named-spdk-store) |
| Copy a pool to another backend | [Copy and verify](#copy-and-verify) |
| Add missing prefixes to a populated pool | [Merge into an existing pool](#merge-into-an-existing-pool) |
| Check a store or recover from an interruption | [Recovery and checks](#recovery-and-checks) |

Wait for the last checkpoint, then stop the workers and `ckv-meta` on both
sides. Keep the source until verification passes and a request hits the
destination cache. Skip formatting if the target store already exists.

## Locate the tools

The [command-line tools and copy protocol](../tools/pool/) are built from
the repository root. The [storage backends](../cascadekv-core/storage/)
implement the on-disk formats. See the [cross-backend tests](../tests/README.md#native-tests)
to exercise copies with a simulated SPDK device.

Both [SPDK](spdk.md) and [io_uring](io_uring.md) include `ckv-pool`,
`ckv-mkfs`, `ckv-fsck` and the helper for the selected backend. For work
on a single backend, use the tools in its installation's `bin` directory.
Only SPDK uses `ckv-mkfs` to format a named store.

For cross-backend copies, use helpers built from the same revision.
If you already installed both backends, pass the other installation's
`bin` directory to `ckv-pool --peer-dir`. To build just the tools and
metadata services from the repository root, run

```bash
cmake -S . -B build/spdk -DCKV_STORAGE_BACKEND=spdk
cmake --build build/spdk --target ckv-pool-spdk ckv-meta -j4
cmake -S . -B build/uring -DCKV_STORAGE_BACKEND=io_uring
cmake --build build/uring --target ckv-pool-io_uring ckv-meta -j4
pool=(build/spdk/ckv-pool --peer-dir "$PWD/build/uring")
```

The Bash array `pool` lets the same command find both helpers. For
SPDK-only work, use `pool=(build/spdk/ckv-pool)`. Keep the same shell
for the examples below.

## Prepare a named SPDK store

For a new store, use a dedicated range on one SSD or a striped set. An example
`store.json` for the offline tools is shown below. Substitute your device
addresses, interval, CPU and SPDK shared memory group.

```json
{
  "backend": "spdk",
  "devices": ["0000:aa:00.0"],
  "offset_mib": 0,
  "snapshot_core": 8,
  "shm_id": 501,
  "read_priority": false,
  "allow_raw_nvme": true
}
```

By default, `ckv-mkfs` uses the space available from `offset_mib` on
each drive. Use zero only for a dedicated, blank device. With multiple
drives, the smallest remaining space determines how many full 128 KiB
stripes each drive can contribute. The total rounds down to whole GiB
and is capped at 64 TiB. A store needs at least 4 GiB.

To reserve a smaller range, set `store_gib` to the **total** across
all drives, including metadata. For example, `"store_gib": 256` on two
drives uses 128 GiB per drive. Use `capacity_gib` separately for each
model. Creating the store does not allocate all its space to one model.

Keep the device order, addresses and offsets fixed. On reopen, CascadeKV
checks the recorded size and never expands the store. If specified,
`store_gib` must match that size. Check the total and free GiB with
`ckv-pool list`.

> [!WARNING]
> Formatting can destroy data. Verify the full range on every device.
> Use only a dedicated, unused range. The tool reads the entire proposed
> range and refuses nonzero data. It also checks for partition signatures
> and earlier MiB-aligned SPDK headers. An earlier header uses the full
> store size as a conservative bound and may exclude extra space on a stripe.

If you already have a named store, run
`build/spdk/ckv-pool list --config store.json` and skip both `ckv-mkfs`
commands below.

For a new store, run a read-only preflight first. For striped stores, a secondary member may
have no header. Pass every known overlapping-device store profile with
`--protect existing.json` on **both** commands. This checks half-open ranges
on each shared member. For protection, an omitted `store_gib` covers
the rest of that drive. A clean scan cannot prove that a zero-filled area
is unallocated. Creation repeats the scan while holding the device locks.

```bash
build/spdk/ckv-mkfs --config store.json --dry-run
```

Run once on the new range, then list the empty store.

```bash
build/spdk/ckv-mkfs --config store.json --create-blobstore
"${pool[@]}" list --config store.json
```

### Create a pool for each model

Generate an [SPDK service profile](spdk.md#2-configure-the-cache) for
each model. Copy the store settings into each profile and choose a
`snapshot_core` distinct from the I/O cores.
Add a unique `pool_name` and set `capacity_gib`
for that pool's KV data (or `capacity` in blocks). Keep `model_config`,
`cores`, `ranks` and the other service settings in the model profile.
For example, use `pool_name` values `qwen-longqa` and `deepseek-longqa`
with 100 GiB each if the store has enough free space.

```bash
"${pool[@]}" create --config qwen-spdk.json
"${pool[@]}" create --config deepseek-spdk.json
"${pool[@]}" list --config store.json
build/spdk/ckv-fsck --config qwen-spdk.json
```

Creation preallocates enough 1 GiB data blobs to hold complete KV blocks.
Allow extra space for Blobstore metadata, pool snapshots and the unused
tail of each data blob. A pool's KV capacity stays fixed after creation.

Check `directory_version` in the output of `ckv-pool list`.

- **Version 3** is the default for newly formatted stores. The first
  2 MiB of the 1 GiB super blob holds two directory copies. Pools share
  the remaining space for descriptors and snapshots. Creation allocates
  more 1 GiB blobs as needed. One pool can span several blobs.
- **Version 2** stores keep a dedicated metadata blob per pool, even
  when you create another pool. Opening a store never converts it. To
  move to version 3, [copy and verify](#copy-and-verify) each pool on a
  separate, newly formatted store. Older tools cannot open version 3.

For version 3, `metadata_blobs` includes the super blob. Each pool's
`metadata_offset` and `metadata_bytes` describe its reserved range in
the shared metadata space, in bytes. The reservation covers a 1 MiB
descriptor area, two snapshot headers and two banks of 144 bytes per
block, rounded up to 128 KiB after page alignment. For example, two
pools of 2,282 and 14,428 blocks need 1.75 MiB and 5 MiB respectively.
Both fit in the super blob with no additional metadata allocation.

Normal startup opens the named pool with the same profile used for creation.

```bash
build/spdk/ckv-meta qwen-spdk.json /absolute/path/to/metadata.sock
```

Do not pass creation flags to the service or calibrator for a named store.
Stop the service and all workers before switching to another pool.
The pool name selects storage. The model fingerprint and cache namespace
still determine whether prefixes can be reused.

## Copy and verify

Every io_uring source or destination must use a [UUID-based
pool](io_uring.md#what-survives-a-restart). The offline tools cannot read
or convert older path-based pools, even at the original path.

Use model service profiles for both endpoints. Keep the same model, KV
layout and data type. Point `dst` at a newly created, unused pool. If it
already contains data, [merge](#merge-into-an-existing-pool) instead.
Use the target machine's staging and I/O settings for inference. The source chunk size
does not need to match.

### Import files into SPDK

The example assumes you created `qwen-spdk.json` and its named pool above.
Check the number of missing blocks and available capacity in the dry run
before copying.

```bash
src=qwen-files.json
dst=qwen-spdk.json
"${pool[@]}" info --config "$src"
"${pool[@]}" copy --src "$src" --dst "$dst" --dry-run
"${pool[@]}" copy --src "$src" --dst "$dst"
"${pool[@]}" verify --src "$src" --dst "$dst"
```

### Export SPDK to files

Set `storage_path` in `qwen-export.json` to a new, empty directory on
the target filesystem. Use the same model settings as the SPDK source.

```bash
"${pool[@]}" create --config qwen-export.json
"${pool[@]}" copy --src qwen-spdk.json --dst qwen-export.json --dry-run
"${pool[@]}" copy --src qwen-spdk.json --dst qwen-export.json
"${pool[@]}" verify --src qwen-spdk.json --dst qwen-export.json
```

After `verify` reports the expected matched block count, you can [recalibrate](configuration.md#offline-calibration)
for the target if the hardware changed. Start `ckv-meta` and vLLM with the
destination profile, the original model weights, cache namespace and hash
settings. Replay a known prompt and check the cached token count.

### Merge into an existing pool

Set `src` and `dst` to the source and destination model profiles.
For an existing destination use `--merge`. The tool checks the model
fingerprint, compares repeated keys, and refuses conflicts and insufficient
capacity before it writes any new blocks. It preserves the target's keys,
assigns local versions to new entries and never evicts data. The dry run
also reads duplicate blocks to compare their contents. Repeating an
identical merge adds no data.

```bash
"${pool[@]}" copy --src "$src" --dst "$dst" --merge --dry-run
"${pool[@]}" copy --src "$src" --dst "$dst" --merge
"${pool[@]}" verify --src "$src" --dst "$dst" --subset
```

### What gets copied

`ckv-pool` selects a helper for each backend. They exchange keys and
writer layout over a local socket and stream committed blocks through
an 8 MiB shared buffer. The target allocates its own storage locations.
No model weights, calibration results or staging buffers are copied.

Full verification checks equal keys, versions, shard counts and data. Subset
verification allows extra destination keys and local versions. It compares
paged data in the source writer's order if the shard count differs. This
case uses up to two extra host buffers of one KV block each. The original
shard count travels with new blocks. MLA stores one copy.

A file and a blob may contain different numbers of blocks. For example,
a DeepSeek-V2-Lite block occupies 7,962,624 bytes. File 0 holds blocks
1–135. The first SPDK data blob holds blocks 1–134, so block 135 starts
at offset zero in the next blob. The tool looks up each endpoint's extent
independently, copies the block in windows and compares every byte on
readback before publishing the target index. The inference chunk size
can differ between pools.

Named SPDK pools save the one-based extent ID in each snapshot entry.
At startup, CascadeKV walks the data blobs in descriptor order to map each
extent to its Blob ID and byte offset. Only entries in the committed
snapshot are cache hits. Unused space in a partially filled blob stays free.

Restart the metadata service and all workers together when changing
versions. The shared 64-bit reference contains the physical shard count in the high
8 bits (zero for MLA) and a one-based extent ID in the low 32 bits. The intervening
24 bits must be zero. SPDK Blob IDs retain their full 64 bits. The file
backend also reads older snapshots with a 32-bit writer tag.

File-to-file copies need disjoint directories. SPDK-to-SPDK copies need
disjoint devices, different `shm_id` values and different snapshot cores.
Use an intermediate file pool to move between pools on the same devices.

## Recovery and checks

Use the store profile to check the whole directory and a model profile
to check that pool's snapshot. Both commands below are read-only.

```bash
build/spdk/ckv-fsck --config store.json
build/spdk/ckv-fsck --config qwen-spdk.json
```

- The store check validates both directory copies, pool descriptors and
  blob ownership, and reports orphan blobs. Run the model check for each
  pool to validate its snapshot as well. Use `verify` with the source
  to compare the KV data byte for byte.
- Each directory copy protects the pool entries and the extension map
  with checksums. Creation publishes a pool after initializing its
  metadata. Deletion updates both copies before reusing space or freeing
  any blob. An extension is freed only when no remaining pool uses it.
  The checker rejects overlapping ranges and missing extensions. After
  an interruption, [repair the directory](#repair-a-named-spdk-store)
  before reclaiming orphan blobs. Neither operation runs automatically.
- After an interrupted copy, keep the source. If no snapshot was published,
  repeat the original command. If keys are already visible, retry with
  `copy --merge` using the same source and destination. The retry compares
  existing keys and repairs a missing snapshot copy even when no keys are
  missing. Run `check` on the destination and `verify` against the source.
  Use `verify --subset` if the destination also holds unrelated keys.
- To permanently remove a named pool, stop all users, check the store and
  explicitly confirm the name, for example
  `ckv-pool delete --config qwen-spdk.json --confirm-name qwen-longqa`.
- SPDK model profiles require a valid `pool_name` for service, calibration,
  inspection, copy and verification. Store-level operations such as
  `ckv-mkfs`, `ckv-pool list` and `ckv-fsck` can use a store-only profile.
  The old single-pool format is unsupported as both source and destination.
  Adding a name cannot convert it. Keep any old data on its original range
  and provision named pools on separate unused space.

### Repair a named SPDK store

Stop all workers and the service. Run `ckv-fsck --config store.json` and
inspect the pool list. Confirm the store UUID from your records. If one
directory copy is damaged or stale, rebuild it from the newest valid copy.

```bash
build/spdk/ckv-fsck --config store.json --repair --confirm-store "$STORE_UUID"
build/spdk/ckv-pool list --config store.json
```

Repair keeps all blobs. It refuses two unreadable copies, conflicting
identities or invalid references. It does not reconstruct KV contents or
a lost snapshot. Check the expected pool list and verify any backups
before freeing space. A missing pool may still have recoverable blobs.

Reclamation permanently deletes all unreachable blobs. It requires two
healthy directory copies, the store UUID and the exact positive count from
the latest check. Skip this step if the count is zero.

```bash
build/spdk/ckv-fsck --config store.json --reclaim-orphans "$COUNT" --confirm-store "$STORE_UUID"
build/spdk/ckv-fsck --config store.json
```
