# Manage KV cache pools offline

Copy saved prefixes between io_uring files and SPDK blobs without running
the model again. On SPDK, a **store** owns a range of one or more devices.
A **pool** holds the cache for one model. Several pools can share a store,
but only one service can use the device set at a time.

For a restart, TP change or a move between directories, start with
[cache reuse](cache_reuse.md). Use the tools below with the pools offline.

| Task | Command | Guide |
| --- | --- | --- |
| Inspect existing device membership | `ckv-fsck --check-members` | [Device ownership](#device-ownership-and-member-records) and [member checks](#check-and-repair-member-records) |
| Format a new SPDK store | `ckv-mkfs --dry-run` first | [Format a store](#format-a-store) |
| Find pools in an existing store | `ckv-pool list` | [Prepare a named store](#prepare-a-named-spdk-store) |
| Add a model without reformatting | `ckv-pool create` | [Create a pool](#create-a-pool-for-each-model) |
| Copy to an empty pool | `ckv-pool copy`, then `verify` | [Copy and verify](#copy-and-verify) |
| Add missing prefixes | `copy --merge`, then `verify --subset` | [Merge](#merge-into-an-existing-pool) |
| Check a pool or investigate an interrupted copy | `ckv-fsck` | [Recovery and checks](#recovery-and-checks) |
| Remove a named pool | `ckv-pool delete --confirm-name` | [Deletion checks](#recovery-and-checks) |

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
Only SPDK uses `ckv-mkfs`. It formats an entire Blobstore. Use
`ckv-pool create` to add a named model pool to an existing store.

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

For a new store, use one dedicated SSD or a striped set of dedicated SSDs. An example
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

Reserve 1 MiB at each end of every namespace for membership. For
`offset_mib: 0`, stripe data starts at 1 MiB. A positive offset retains
its exact position. Keep the configured value unchanged on reopen even
when two values map to the same byte position. With multiple
drives, the smallest remaining space determines how many full 128 KiB
stripes each drive can contribute. The total rounds down to whole GiB
and is capped at 64 TiB. A store needs at least 4 GiB.
Even a nonzero `offset_mib` leaves the member records at the physical ends
of the namespace. It does not protect an existing partition table or RAID.

To reserve a smaller range, set `store_gib` to the **total** across
all drives, including metadata. For example, `"store_gib": 256` on two
drives uses 128 GiB per drive. Use `capacity_gib` separately for each
model. Creating the store does not allocate all its space to one model.

Keep the device order, addresses and offsets fixed. On reopen, CascadeKV
checks the recorded size and never expands the store. If specified,
`store_gib` must match that size. Check the total and free GiB with
`ckv-pool list`.

> [!WARNING]
> Formatting can destroy data. Use dedicated namespaces with both ends
> free. Never use a member of an active or stopped RAID, an unmounted file
> system, or a device with unknown allocation history. An all-zero region
> can still belong to a different application.

#### Device ownership and member records

Each device stores a 4 KiB member directory at byte 0 and a second copy in
the final complete 4 KiB page of each namespace. Both copies
contain a generation, CRC, SSD serial, namespace ID, PCI address and up
to 71 ranges. Each range records the store UUID, stripe placement, member
index and count, size and layout checksum. All members must agree. Keep
the addresses in canonical lowercase PCI format and preserve their order.

Fast formatting checks fixed locations under the device locks. It checks
common partition, filesystem, RAID and Blobstore signatures, validates
the member directories and excludes overlapping ranges. First use also
checks that both reserved regions are blank. New stores require a blank
4 KiB superblock location. Existing payload bytes elsewhere are not
scanned by default and can be overwritten during later use.

Specify a single `--config` and at most one `--confirm-store`. Repeat
`--protect` to exclude several stores. The CLI rejects duplicate JSON
keys in the target and protected profiles. Pass `--dry-run` on the command
line. Putting `dry_run` or other mkfs switches in the target JSON is an
error. Check the reported device count, offset and size before formatting.

Use `--init-device` only to claim a set of dedicated, unregistered devices.
This asserts ownership of the devices, including any space outside the
first store. Blank records alone cannot establish ownership. The command
refuses a mix of registered and unregistered members. Never use it to
reopen or repair a store.

For an additional check, append `--check-zero` to both preflight and
creation. This reads all unregistered space up to the end of the proposed
range on each drive, including gaps before the range, and rejects nonzero
data. The scan can be slow. It cannot prove ownership and does not replace
`--init-device`. Neither option can be used with `--force`.

Two separate 4 KiB generation records live 512 KiB from each end (the
end is rounded down to 4 KiB). They bind the generation, directory CRC and
namespace capacity. Updating a member writes and reads back the tail
directory, tail generation record, head directory and head generation
record in that order. Each NVMe write uses FUA. Generation numbers are
local to a namespace. The same store can share its members with different
neighbors. The two copies on a member must agree in normal operation.
A rollback of both directory pages is detected if a newer generation
record survives. Rolling back all four records together cannot be detected
from these records alone.

#### Format a store

Registered ranges are checked automatically. For extra exclusions, pass
`--protect existing.json` for each known range on both preview and creation.
The helper compares intervals on every shared device. For this comparison,
an omitted `store_gib` extends to the end of the device. Set explicit sizes
when reserving several ranges. A protected profile cannot authorize
overwriting a registered range.

**First use on dedicated devices.** Preview the proposed placement.

```bash
build/spdk/ckv-mkfs --config store.json --init-device --dry-run
```

Check the device order in the profile and the reported count, offset and
size. After a successful preview, initialize once and record the store UUID.

```bash
build/spdk/ckv-mkfs --config store.json --init-device
"${pool[@]}" list --config store.json
```

**Additional store on already registered devices.** Specify the new offset
and size in a separate profile. Omit `--init-device`. If the first store used
automatic sizing, check that a disjoint range actually fits.

```bash
build/spdk/ckv-mkfs --config another.json --dry-run
```

After checking the preview, create the additional store.

```bash
build/spdk/ckv-mkfs --config another.json
```

A mkfs preview takes exclusive access and runs the preflight checks without
writing, even with `--init-device`, `--force` or `--discard`. A benchmark
preview only resolves settings and never opens the devices.

#### Replace an existing store

Replacing a store destroys **every pool** in it. Run
`build/spdk/ckv-pool list --config store.json` and compare the `store=`
value with your records. Set `STORE_UUID` to that 32-character hex value.
The `uuid=` on a pool line identifies only that model pool.

```bash
build/spdk/ckv-mkfs --config store.json --force --confirm-store "$STORE_UUID" --dry-run
```

Proceed only after verifying the preview and backing up any data you need.

```bash
build/spdk/ckv-mkfs --config store.json --force --confirm-store "$STORE_UUID"
```

- `-f` / `--force` requires matching membership, a healthy catalog and
  the current store UUID. A successful rebuild generates a new UUID.
- Both creation and replacement first persist pending records, then
  initialize and audit the store before marking all copies committed.
  A pending range blocks formatting on that member. Other committed
  ranges can still open if the directory and generation copies agree.
- `--discard` requests NVMe deallocation of the selected stripes before
  initialization. This is destructive and can take time. It is disabled by
  default and does not guarantee secure erasure. A device error can leave
  a partially discarded range.

#### Check and repair member records

Stop all users of the affected devices. Inspect the correct store profile
and compare the current and previous UUIDs with your records. The check
is read-only and returns a failure status when repair is required.

```bash
build/spdk/ckv-fsck --config store.json --check-members
```

If all members are healthy, skip repair. For a damaged copy or pending
update, first identify the recoverable store as described below. Set
`STORE_UUID` to its verified UUID before running the repair.

```bash
build/spdk/ckv-fsck --config store.json --repair-members --confirm-store "$STORE_UUID"
build/spdk/ckv-fsck --config store.json --check-members
build/spdk/ckv-fsck --config store.json --store-only
```

Repair requires at least one valid generation record per drive and a
directory matching the newest valid generation and checksum. It validates
identity, geometry and every member, then audits the actual Blobstore
through a read-only overlay before writing. For a pending replacement,
use the previous UUID if the old catalog is intact, or the new UUID if the
new catalog is complete. A wrong UUID never authorizes repair. Repair
restores missing replicas and finishes eligible pending records. It does
not issue discard, create a store, or change pool data. The separate
`--repair` operation repairs catalog mirrors.

If an older generation record conflicts with a newer valid directory that
might contain other stores, stop and preserve both copies. Repair rewrites
the member directory for the entire device. An audit of one store alone
cannot establish the ownership of every other range.

If both directories are lost, both generation records are invalid, the
membership is incomplete, or neither catalog passes audit, stop. Preserve
the devices for recovery from a verified backup. An interrupted first
creation without a complete catalog is one such case.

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

<details>
<summary>How to read the metadata space reported by ckv-pool list</summary>

The first 2 MiB of the 1 GiB super blob hold two copies of the pool
directory. Pools share the remaining space for descriptors and snapshots.
Creation allocates more 1 GiB blobs as needed. One pool can span several
blobs.

In `ckv-pool list`, `metadata_blobs` includes the super blob. Each pool's
`metadata_offset` and `metadata_bytes` describe its reserved range in
the shared metadata space, in bytes. The reservation covers a 1 MiB
descriptor area, two snapshot headers and two banks of 144 bytes per
block, rounded up to 128 KiB after page alignment. For example, two
pools of 2,282 and 14,428 blocks need 1.75 MiB and 5 MiB respectively.
Both fit in the super blob with no additional metadata allocation.

</details>

Normal startup opens the named pool with the same profile used for creation.

```bash
build/spdk/ckv-meta qwen-spdk.json /absolute/path/to/metadata.sock
```

Do not pass creation flags to the service or calibrator for a named store.
Stop the service and all workers before switching to another pool.
The pool name selects storage. The model fingerprint and cache namespace
still determine whether prefixes can be reused.

## Copy and verify

Use an [io_uring pool with a stable UUID](io_uring.md#what-survives-a-restart)
and a named SPDK pool. For a cross-backend copy, [locate both helpers](#locate-the-tools)
and define the `pool` array before running the commands below.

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

File-to-file copies need disjoint directories. SPDK-to-SPDK copies need
disjoint devices, different `shm_id` values and different snapshot cores.
Use an intermediate file pool to move between pools on the same devices.

<details>
<summary>How files, blobs and extent IDs map to the same KV blocks</summary>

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

The shared 64-bit reference contains the physical shard count in the high
8 bits (zero for MLA) and a one-based extent ID in the low 32 bits. The intervening
24 bits must be zero. The file backend persists this reference directly.
SPDK stores the shard count separately from the extent ID. SPDK Blob IDs
retain their full 64 bits.

</details>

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

### Repair a named SPDK store

Stop all workers and the service. Run `build/spdk/ckv-fsck --config store.json`
and `build/spdk/ckv-pool list --config store.json`. Set `STORE_UUID` to the
verified `store=` value. If one pool directory copy is damaged or stale,
rebuild it from the newest valid copy. For device membership errors, use
the [member checks](#check-and-repair-member-records) first.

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
the latest check. Set `COUNT` to the reported `orphans=` value. Skip this
step if the count is zero.

```bash
build/spdk/ckv-fsck --config store.json --reclaim-orphans "$COUNT" --confirm-store "$STORE_UUID"
build/spdk/ckv-fsck --config store.json
```
