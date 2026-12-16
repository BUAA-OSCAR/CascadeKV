# Figure 11 · Continuous eviction

Compare 1 MiB reads with and without eviction at 16 MiB/s of writes
in both arms. Concurrency is the number of outstanding reads at the
backend. The native benchmark bypasses vLLM and GPU copies.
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

`fig11-1mib-summary.csv` reports median paired bandwidth loss by concurrency.
P99 is the 99th percentile of paired bandwidth losses across runs.
For P99, add `--pairs 100 --extra-pairs 50` to both runs in a fresh output root.
