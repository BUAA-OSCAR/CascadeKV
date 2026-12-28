# Figure 10 · Single-block pipeline

[Claims and expected runtimes](../README.md#claims-and-expected-runtimes) · 2–4 min for all three drive counts.

The original Figure 10 setup used **one GPU and two SSDs in RAID0**.
Follow the [SPDK setup](../README.md#storage-setup). The driver uses the
first GPU in `AE_GPUS` and the first two NVMe controllers in
[`AE/bdev.json`](../bdev.json) with 128 KiB strips for this run.

```bash
python AE/Figure10/run.py "$OUT/10" --drives 2
```

Omit `--drives` to sweep 1, 2 and 4 SSDs separately. Use a fresh output
directory for each invocation. In a full sweep, select `drives == 2`
in `summary.json` for the two-SSD comparison.

Each sample loads one 48, 8 or 24 MiB block. The read completion callback
submits the next chunk (logical QD 1), allowing its read to overlap the
previous chunk's GPU copy. This sweep is independent of TP2 calibration.

After two warm-ups, the driver records 50 pairs per point in `samples.csv`.
For each block size, `summary.json` reports two speedups.

- `speedup_vs_whole` uses the unsplit block as the baseline in the figure
  caption. Divide its median pipeline time by the median for each chunk size.
- `speedup` measures overlap at the same chunk size. It takes the median
  of the paired serial-to-pipeline time ratios.

The submitted figure marks 4, 1 and 2 MiB for the 48, 8 and 24 MiB blocks.
The two baselines can yield different peak sizes.
