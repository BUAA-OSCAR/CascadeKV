# CascadeKV benchmark results

| Question | Measurement |
| --- | --- |
| How long did the five systems take to answer a cached batch? | [Llama-3.3-70B at TP=8](#llama-33-70b-at-tp8) |
| How much SSD bandwidth did Qwen use during inference? | [SSD bandwidth and I/O overlap](#ssd-bandwidth-and-io-overlap) |
| When was the cache usable after a service crash? | [Crash recovery](#crash-recovery) |

## Llama-3.3-70B at TP=8

Each system answered 90 distinct cached prompts in one measured Query
pass on eight A100 GPUs and four PM1743 SSDs. CascadeKV completed the
batch in **34.58 s with SPDK** and **34.67 s with io_uring**. Both read
900 GiB from storage. Fill and model loading are excluded.

See the [five-system table and metric definitions](llama70b_tp8/README.md#reference-run)
for SSD and E2E bandwidth, latency, per-system read volume and
[reproduction steps](llama70b_tp8/README.md#1-prepare-the-host).
The [regular offline benchmark](README.md#run-the-offline-benchmark)
uses repeated prompts and measures a different workload.

## SSD bandwidth and I/O overlap

We ran Qwen2.5-14B in BF16 on two NVIDIA A100 GPUs with four Samsung
PM1743 SSDs and SPDK. ShareGPT includes both fill and replay. Both runs
used asynchronous restores. The current [comparison runner](README.md)
also uses asynchronous CascadeKV restores. Its SPDK read queue depth is 4
per rank. The SPDK perf reference below uses a separate per-drive setting.

| Workload | SSD read rate | Share of SPDK perf rate | GPU copy time overlapping SSD reads |
| --- | ---: | ---: | ---: |
| ShareGPT, 17,726 requests | 24.53 GiB/s | 91.0% | 92.9% |
| Offline vLLM, 90 requests | 22.74 GiB/s | 84.4% | 98.6% |

The reference was **26.94 GiB/s**, the mean of three SPDK perf runs
on prewritten data with 1 MiB sequential reads and queue depth 32 per
drive. We count only time with a read in flight. The overlap percentage
is the fraction of GPU copy time during which at least one SSD read was
also in flight. Both measurements merge overlapping intervals across
ranks. See [bandwidth accounting](README.md#read-the-results).

## Crash recovery

We wrote 21,845 blocks of synthetic data using
Qwen2.5-14B's single-GPU layout (48 MiB per block, 1,023.98 GiB total)
through io_uring to an ext4 RAID 0 array of two Samsung PM1743 SSDs.
After the snapshot completed, we killed the metadata service and
requested eviction of the layout and snapshot files from the page cache.

We timed one restart of the production `ckv-meta` process. The first
successful lookup took 351.7 ms from launch, including 45.2 ms to rebuild
the index. Opening the worker and reading the first block brought the
total to 659.7 ms. All 21,845 keys were found and the first block matched
byte for byte. The test excluded model loading, GPU transfers and
calibration. It measured a process restart on a running host. Changes
after the last completed snapshot can be lost.
