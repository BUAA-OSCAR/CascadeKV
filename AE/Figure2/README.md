# Figure 2 · ShareGPT I/O

[Claims and expected runtimes](../README.md#claims-and-expected-runtimes) · 2–4 min for both passes.

Use [LMCache Disk](../patches/) with Qwen2.5-14B, TP2 and an idle
[RAID0 array](../). Keep port 8162 free.

```bash
python AE/Figure2/prepare.py /path/to/ShareGPT_V3_unfiltered_cleaned_split.json "$OUT/sharegpt.json"
python AE/Figure2/run.py "$OUT/2" --trace "$OUT/sharegpt.json" --model "$MODEL"
```

The mixed pass records 64 sessions (324 requests). The read-only pass
replays the same input histories with KVCache saves disabled.
`mixed.csv` and `readonly.csv` contain 250 ms samples. `summary.json`
reports GB/s. Keep `histories.json` private because it contains prompts.
