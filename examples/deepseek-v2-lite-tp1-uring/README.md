# DeepSeek-V2-Lite-16B with CascadeKV and io_uring

Run the Figure 8 vLLM benchmark with BF16 weights on one or two A100 GPUs.
Both profiles use the full pipeline, asynchronous KV restore and zero
parameter offload. The [launcher](run-vllm.sh) shares the
[benchmark driver](../qwen2.5-14b-tp1-uring/benchmark.py) and bandwidth
accounting with Qwen2.5-14B.

## Choose a profile

Follow the [CUDA io_uring build instructions](../../docs/io_uring.md#build).
Use the AE vLLM 0.18.0 environment and run the commands from the repository
root. Install `numactl` for CPU and memory binding during calibration.

| Setting | [TP=1](benchmark.json) | [TP=2](benchmark-tp2.json) |
| --- | ---: | ---: |
| Template GPU IDs | 0 | 6, 7 |
| I/O CPUs | 48 | 48, 49 |
| Snapshot CPU | 49 | 50 |
| Prompt tokens | 32,768 | 100,000 |
| Staging per rank | 22 GiB | 25 GiB |
| Blocks per rank | 138,084 | 69,042 |
| Disk per rank | ~1 TiB | ~512 GiB |
| Read QD per rank | 32 | 32 |

For the compressed MLA cache, one 256-token block contains
`256 × 27 layers × (512 + 64) × 2 bytes = 7,962,624 bytes` (7,776 KiB).
Each rank stores the full latent and RoPE vector. Keep `io.block_bytes`
unchanged at TP=2. The two-rank profile halves the block count per rank.
To request the highest CUDA stream priority for MLA restores, set
`io.mla_restore_high_priority` to `true` in the benchmark JSON. The default
is `false`. The worker logs the actual priority of each restore stream
when enabled. See [I/O scheduling](../../docs/io_uring.md#io-scheduling).

Leave `replicated_mla` unset. That option selects a different, SPDK-only
storage scheme.

```bash
ex=examples/deepseek-v2-lite-tp1-uring
export CKV_PREFIX="$PWD/build/uring/install"
work=$(mktemp -d "$PWD/build/deepseek-XXXXXX")
cp "$ex/benchmark.json" "$work/input.json"  # For TP=2 copy benchmark-tp2.json instead.
echo "$work/input.json"
```

Edit this copy. The AE loader expects `deepseek-V2-Lite-16b/config.json`
under `model_root`. Check capitalization. Select idle GPUs, I/O cores,
a separate snapshot core and a scratch mount on the same NUMA node.
If the mount root is read-only for your account, add a top-level
`"scratch_subdir": "my-dir"` using an existing writable directory
relative to `scratch_mount`. The launcher requires about 1 TiB of space
plus 4 GiB of headroom and removes its temporary pool on normal exit.

## Calibrate and run

Use the first GPU and I/O CPU of the chosen profile. These example
values match the TP=1 template. For the supplied TP=2 template change
`CUDA_VISIBLE_DEVICES` to `6` for the calibration command only.

```bash
CUDA_VISIBLE_DEVICES=0 numactl --physcpubind=48 --membind=1 \
  "$CKV_PREFIX/bin/ckv-calibrate" "$work/input.json" --gpu 0 --rounds 5 \
  > "$work/calibrated.json" &&
  "$ex/run-vllm.sh" --config "$work/calibrated.json" --dry-run
```

Check the resolved model, rank count, profile and block size. The preview
does not check device availability or run inference. After a successful
preview, use the same calibrated file for repeated runs.

```bash
"$ex/run-vllm.sh" --config "$work/calibrated.json"
```

To use [automatic calibration](../../docs/io_uring.md#automatic-calibration-on-first-startup),
pass `"$work/input.json"` instead. Each new temporary pool then incurs the
calibration cost. Progress is recorded in `meta.log`.

The launcher replays 30 prompts three times with 16 output tokens per
request. See `summary.json` for latency, `bandwidth.json` for SSD and
end-to-end GiB/s, and `engine.log` for worker details. By default these
files are under `build/fig8-deepseek-tp1/run-*` or
`build/fig8-deepseek-tp2/run-*`. Pass `--output` to choose a new directory.

## Small persistent pool

For a separate TP=1 service, copy [io.json](io.json) and
[connector.json](connector.json). They configure 135 blocks (one
1,025.15625 MiB file) and 1 GiB of private staging. Edit the storage
path and CPU IDs, calibrate the I/O profile, and set the connector's
`io_config` and `metadata_socket` to the matching absolute paths.
Follow the [persistent pool instructions](../../docs/io_uring.md#persistent-pools).
Keep the DeepSeek namespace and pool separate from Qwen.
