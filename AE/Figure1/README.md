# Figure 1 · Single-request bandwidth

[Claims and expected runtimes](../README.md#claims-and-expected-runtimes) · 3–6 min for all four cases.

Replay one 16,384-token prompt per inference backend with TP2. Follow the
[AE setup](../). The standalone SPDK reference issues 48 MiB random reads
at QD 4 and needs exclusive access to the SSDs.

```bash
bash AE/Figure1/run.sh spdk "$OUT/1"
```

On RAID0, use the [patched baselines and pinned versions](../patches/).
Keep ports 25151, 25152 and 19003 free.

```bash
bash AE/Figure1/run.sh direct "$OUT/1"
bash AE/Figure1/run.sh buffered "$OUT/1"
bash AE/Figure1/run.sh mooncake "$OUT/1"
python AE/Figure1/report.py "$OUT/1"
```

`summary.csv` and `summary.json` report stage bandwidth in GiB/s and
the percentage of the 32 GiB/s reference.
