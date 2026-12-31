# Reuse a KV cache

A cache belongs to a particular set of model weights and a compatible KV
layout. Use the same inference engine at both ends. Keep vLLM and SGLang
in separate pools because their prefix keys and page layouts differ.

| What changes? | What to do |
| --- | --- |
| A service restarts | [Reopen the existing pool](#restart-a-service). |
| Directory, filesystem or host | [Move the whole io_uring pool](#move-a-file-pool). |
| io_uring ↔ SPDK | [Copy committed blocks offline](#change-storage-backends). |
| Tensor parallelism (TP) | [Update the worker configuration](#change-the-gpu-count). |
| Accelerator family | [Check the tested combinations](#change-accelerators) before moving any data. |
| Model weights or incompatible layout | Use a new pool and a new `cache_namespace`. |

## Restart a service

1. Stop new requests and let outstanding writes finish. Wait for `ckv-meta`
   to log a completed snapshot covering the prefixes you want to keep.
2. Stop the inference workers, then stop `ckv-meta`. For SGLang, follow
   the [linker shutdown procedure](sglang.md#shut-down-with-spdk).
3. Start `ckv-meta` with the original profile and socket. Wait for
   `CascadeKV metadata ready` before launching the workers.

After a crash, stop surviving workers first. The service can recover the
last valid snapshot. Later writes may be lost. The snapshot is an index,
so keep the KV data with it.

For vLLM, keep the [prefix identity settings](configuration.md#reuse-cached-prefixes-after-a-restart)
stable, including the hash seed and namespace. Use the same token IDs
for the check below. A change to the chat template can change the prefix.

## Move a file pool

Stop the service as above. Copy the **entire** `storage_path` directory,
including the pool identifier, snapshot files and all KV data, into an
empty destination. You can also remount the same filesystem at a new path.
The destination must support the [file backend requirements](io_uring.md#storage-layout).

Update `storage_path` in `io.json`. If you moved the profile, update
`io_config` and `metadata_socket` in the connector too. Point every worker
at the same copy. Run only one metadata service against that pool.

## Change storage backends

Use [ckv-pool copy and verify](pool.md#copy-and-verify) with both services
stopped and the two backend helpers built from the same revision.
Create an empty destination pool, preview with `copy --dry-run`, then
run `copy` and `verify`. To add missing prefixes to a populated destination,
use [`copy --merge` and `verify --subset`](pool.md#merge-into-an-existing-pool).

The tool moves committed KV blocks and their keys. Files and blobs may
pack different numbers of blocks. The destination assigns its own storage
locations. Keep the destination's staging budget and transfer settings.

## Change the GPU count

For a TP change, keep the same backend, accelerator family and pool
capacity. Update `ranks`, I/O cores, visible devices and the engine's TP
size together. Follow the [TP checklist](configuration.md#reuse-a-pool-across-tp-sizes)
for the supported layouts and shared memory requirements. A TP change
alone does not require a second copy of the pool.

## Change accelerators

We verified **AMD MI210 → NVIDIA A100** with Qwen2.5-14B and
DeepSeek-V2-Lite on io_uring and SPDK using vLLM, BF16, TP=1 and
16-token pages. This test covers that direction and configuration only.
Use separate pools for Ascend and CUDA. For a new AMD deployment,
follow the [standalone HIP setup](hip.md).

## Verify reuse at the destination

After a change in hardware or storage path, [recalibrate offline](configuration.md#offline-calibration)
on the destination or omit `calibration.json` to use the default transfer
size. The service does not check which machine produced the measurements.

Start the destination service and replay a known prompt before sending
other traffic. A recovered block count confirms that the index loaded.
To confirm the request actually reused KV data, check the change in
vLLM's external prefix hit counter for [io_uring](io_uring.md#5-restart-and-check-the-cache-hit)
or [SPDK](spdk.md#5-restart-and-check-the-cache-hit), or follow the
[SGLang restart check](sglang.md#verify-a-cache-hit). Keep the source
until you have verified the copy and the hit.
