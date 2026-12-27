# Figure 10 · Single-block pipeline

[Claims and expected runtimes](../README.md#claims-and-expected-runtimes) · 2–4 min for all three drive counts.

Use the [SPDK build](../). Each sample loads one 48, 8 or
24 MiB block on the first GPU in `AE_GPUS`.

```bash
python AE/Figure10/run.py "$OUT/10" --drives 1 2 4
```

`samples.csv` holds individual timings. In `summary.json`, `speedup`
compares serial and pipelined loads at the same chunk size.
Use `speedup_vs_whole` for Figure 10. Its baseline is the unsplit block.
This standalone benchmark uses whole-model block sizes, independent of
the connector's per-rank chunk selection.
