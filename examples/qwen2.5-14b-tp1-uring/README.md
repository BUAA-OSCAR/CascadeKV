# Qwen2.5-14B with CascadeKV and io_uring

Run the Figure 8 vLLM benchmark on one or two A100 GPUs, or use the
[small persistent pool](#small-persistent-pool) for a separate vLLM service.
Follow the [build instructions](../../docs/io_uring.md#build) first.
Run all commands from the repository root in the same Bash session.

## Choose a benchmark profile

Use the AE vLLM 0.18.0 environment and `numactl`. The [launcher](run-vllm.sh)
uses the local `.venv` when available. Set `VLLM_PYTHON` to override the
instrumented vLLM package directory.

| Setting | One A100, TP=1 | Two A100s, TP=2 |
| --- | ---: | ---: |
| Template | [benchmark.json](benchmark.json) | [benchmark-tp2.json](benchmark-tp2.json) |
| GPU IDs in template | 0 | 6, 7 |
| I/O CPUs | 48 | 48, 49 |
| Snapshot CPU | 49 | 50 |
| Prompt tokens | 32,768 | 100,000 |
| KV block per rank | 48 MiB | 24 MiB |
| Staging per rank | 22 GiB | 25 GiB |
| Disk space per rank | ~1 TiB | ~512 GiB |
| Read QD per rank | 32 | 32 |

Both profiles use BF16, full KV offload, asynchronous restore and no
parameter offload. The workload replays 30 prompts in three seeded,
shuffled passes with 16 generated tokens per request. The single-card
profile shortens the prompt to fit a 40 GiB A100.

```bash
ex=examples/qwen2.5-14b-tp1-uring
b=build/uring
export CKV_PREFIX="$PWD/$b/install"
tp=1  # Set to 2 for the two-GPU profile.
work=$(mktemp -d "$PWD/$b/qwen-tp$tp-XXXXXX")
case "$tp" in
  1) cp "$ex/benchmark.json" "$work/input.json" ;;
  2) cp "$ex/benchmark-tp2.json" "$work/input.json" ;;
esac
echo "$work/input.json"
```

Edit the printed file for your host. Set `model_root` to the parent of
`Qwen2.5-14B`. Check `gpu` or `gpus`, `numa_node`, `io.cores` and
`io.snapshot_core`. Choose an idle GPU and SSD on the same NUMA node
when possible. Use a dedicated `scratch_mount` and an existing writable
`scratch_subdir` relative to it. The launcher preallocates about 1 TiB
total and requires another 4 GiB free. It removes the temporary pool on
normal exit.

## Calibrate and run

Use the first GPU, first I/O CPU and NUMA node in your edited profile.
The values below match the supplied templates. The calibration tool sees
the selected GPU as device 0. Each run creates a new pool, so reuse the
calibrated JSON to avoid measuring at every launch.

```bash
gpu=0
if [ "$tp" = 2 ]; then gpu=6; fi
CUDA_VISIBLE_DEVICES="$gpu" numactl --physcpubind=48 --membind=1 \
  "$CKV_PREFIX/bin/ckv-calibrate" "$work/input.json" --gpu 0 --rounds 5 \
  > "$work/calibrated.json" &&
  "$ex/run-vllm.sh" --config "$work/calibrated.json" --dry-run
```

Check that calibration succeeded and review the resolved settings.
The preview does not start inference or check hardware availability.

```bash
"$ex/run-vllm.sh" --config "$work/calibrated.json"
```

To use [automatic calibration](../../docs/io_uring.md#automatic-calibration-on-first-startup),
pass `"$work/input.json"` instead. The service writes its progress to
`meta.log`. Recalibrate after changing devices, NUMA placement or QD.

Results appear in `build/fig8-qwen-tp1/run-*` or `build/fig8-qwen-tp2/run-*`.
Use `--output /path/to/new-run` for a new results directory. Check
`summary.json` for latency and `bandwidth.json` for SSD and end-to-end
GiB/s. The run also records engine and I/O settings, requests, logs and
per-rank traces. The recorded temporary pool and socket paths expire
when the run finishes.

## Small persistent pool

For a standalone TP=1 service, use [io.json](io.json) and
[connector.json](connector.json). This profile holds 28 KV blocks of
48 MiB each and uses 1 GiB of private staging. Keep the configuration
directory outside the pool.

```bash
ex=examples/qwen2.5-14b-tp1-uring
b=build/uring
conf=$(mktemp -d "$PWD/$b/qwen-service-XXXXXX")
cp "$ex/io.json" "$ex/connector.json" "$conf/"
echo "$conf"
```

Set `storage_path` in the copied `io.json` to an empty directory on the
intended SSD. Check the CPU IDs. In the copied `connector.json`, set
`io_config` and `metadata_socket` under `kv_connector_extra_config` to the absolute
paths of `io.calibrated.json` and `metadata.sock` under the printed directory.
Keep `capacity` identical in the two files.

```bash
"$b/install/bin/ckv-calibrate" "$conf/io.json" > "$conf/io.calibrated.json" &&
  "$b/install/bin/ckv-meta" "$conf/io.calibrated.json" "$conf/metadata.sock"
```

After the ready message, supply the edited connector JSON as the KV
transfer configuration to vLLM. On restart, reuse the same directory
and run only the `ckv-meta` command. See the [persistent pool guide](../../docs/io_uring.md#persistent-pools)
for shutdown and recovery.
