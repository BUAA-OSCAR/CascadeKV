# Figure 11 · Continuous eviction

[Claims and expected runtimes](../README.md#claims-and-expected-runtimes) · 8–9 h for both backends.

Compare 1 MiB reads with and without eviction at 16 MiB/s of writes
in both arms. Concurrency is the number of outstanding backend reads.

[CascadeKV](native.cpp) pins 1,024 keys before timing and reads their
extents directly through the SPDK backend. `ckv-meta` handles eviction.
The timed reads exclude key lookup, vLLM scheduling and GPU copies.
[LMCache Disk](disk.py) uses `LocalDiskBackend` with `O_DIRECT`.

Use the [AE setup](../). Verify the SSD addresses, worker core and
`snapshot_core` in [io.json](io.json) and set `allow_raw_nvme` to true.
The driver starts `build/ckv-meta` with a fresh pool for each arm.
Use 4096 blocks in the profile. The driver selects 2048 for the eviction
arm and 4096 for the control.
**Raw writes destroy existing data.**

```bash
numactl --cpunodebind="${AE_NUMA_NODE:-0}" --membind="${AE_NUMA_NODE:-0}" \
  python AE/Figure11/run.py cascadekv "$OUT/11"
```

Once the benchmark exits, mount RAID0 and run [LMCache Disk](../patches/) with O_DIRECT.

```bash
AE_GPUS=${AE_GPUS:-0,1}
CUDA_VISIBLE_DEVICES="${AE_GPUS%%,*}" python AE/Figure11/run.py disk "$OUT/11"
python AE/Figure11/report.py "$OUT/11"
```

Each backend collects 100 valid pairs at each of seven concurrency levels
(700 pairs per backend, 1,400 total), with up to 50 replacement pairs per point.

`fig11-1mib-pairs.csv` records all attempts. For each valid pair, the report
computes `loss_pct = 100 × (1 − eviction / headroom)` from the two read
bandwidths. A negative loss means the eviction run was faster.

`fig11-1mib-summary.csv` reports the mean, P50 and P99 bandwidth loss for
each backend and concurrency level. P99 uses inclusive linear interpolation
over the 100 valid paired losses.
