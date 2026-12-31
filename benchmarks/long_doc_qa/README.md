# Long Doc QA

Compare CascadeKV, LMCache LocalDisk and SGLang HiCache FastFile with
streaming HTTP requests on one GPU (BF16, TP=1). To measure restores
from a populated CascadeKV pool, [run Fill and Query separately](#fill-once-and-reuse-the-pool).
For a single offline batch, use [vLLM Benchmark](../README.md#run-the-offline-benchmark).

| Model | Documents | Measured requests |
| --- | ---: | ---: |
| `qwen` (Qwen2.5-14B) | 16 | 32 |
| `deepseek` (DeepSeek-V2-Lite) | 100 | 200 |

In a full run the client sends five short requests, warms each document once, waits for
writes to settle and queries each document twice in random order (seed 0).
It keeps up to four requests in flight with 16 output tokens at most.
The length parameter is 32,768. The prompt also includes a document ID, so
the actual input token count can differ. The server context limit is 33,024.

Each invocation first runs a service without external storage to measure
memory use. It then starts the selected system. The Query timer excludes
this setup. Use [the result checks](#verify-results) to distinguish cached
tokens from bytes actually read from SSD.

## Preview

From the repository root with Python 3.10+ on Linux, preview both service
commands, generated configuration and client arguments without GPU access,
weights or storage allocation.

```bash
qa=benchmarks/long_doc_qa
python3 "$qa/run.py" --model deepseek --system cascadekv --dry-run
```

## MI210

Select the [HIP build](../../docs/hip.md) with `--ckv-prefix` and add
`--rocm --system cascadekv` to the run command. The baseline and the
measured server both use TRITON_ATTN for Qwen and TRITON_MLA for DeepSeek.
The same options apply to full, fill and query phases on io_uring and SPDK.
The launcher records the accelerator and GPU model in `launch.json`.

```bash
python3 benchmarks/long_doc_qa/run.py --model deepseek --system cascadekv --rocm --dry-run
```

## Fill once and reuse the pool

For CascadeKV, choose a phase with `--phase`. LMCache and FastFile keep the
original full run. Each invocation uses a fresh result directory and a
separate memory baseline without a connector. The baseline cannot populate
the measured pool.

| Phase | Pool | Requests sent to the measured server |
| --- | --- | --- |
| `full` (default) | Create a new pool | Five short requests, one pass over the documents, then two shuffled passes |
| `fill` | Create a new pool and wait for a checkpoint | One pass over the documents |
| `query` | Open an existing pool with committed blocks | Two shuffled passes without initialization or warmup |

For split runs and SPDK, set `--ckv-prefix` to the installation directory
for the selected backend. The benchmark uses the bundled
[pool tools](../../docs/pool.md) to check or create the pool.
Stop any service using the pool before running the benchmark.
Keep the same model path, weights, tokenizer and connector settings.
Query mode checks the saved index before starting the model. It skips the
fill phase but retains normal connector behavior on a cache miss, including
writeback. Check `cached_pct` and `native_read_bytes` in the query result.

### Size a checkpoint

`fill` always waits for a published snapshot. `full` waits for one when
`--devices` is absent, including on SPDK. With `--devices`, `full` checks
disk idleness only. `query` requires an existing nonempty index and does
not require the fill threshold.

Each document contributes `32768 // 256 - 1 = 127` blocks to the minimum
checkpoint. A 48 GiB Qwen pool holds only 1,024 blocks, below the
2,032 required for the default 16 documents.

| Model | Required checkpoint | Minimum configured blocks | Minimum whole GiB |
| --- | ---: | ---: | ---: |
| Qwen2.5-14B | 2,032 | 2,096 | 99 |
| DeepSeek-V2-Lite | 12,700 | 12,959 | 97 |

The runner checks the background recycler's target before launching the
baseline. For capacity `C` blocks the target is
`C - min(C // 8, max(64, C // 50))`. A snapshot can transiently exceed
this target. The benchmark requires the target itself to cover the
checkpoint so results do not depend on when recycling runs. These minima
cover the checkpoint test only and do not guarantee a full cache hit rate.

Inspect `capacity_plan` in `--dry-run` output. The runner uses the model's
`config.json` to compute BF16 block size. Without that file a preview uses
the table's reference geometry and marks it as estimated. A real run
requires the file. New io_uring pools also need free disk space for the
payload rounded up to whole GiB plus 38 GiB per 512 GiB, scaled up to
the next whole GiB with a minimum of 4 GiB extra. `free_gib` gives the
required total. A preview does not check the host's available space.

### io_uring

Choose an unused directory under an existing writable parent. Set the
model and cgroup paths as described below. Use a new output path each time.
The second command reuses the first command's pool.

```bash
qa=benchmarks/long_doc_qa
common=(--system cascadekv --model qwen --model-dir /models/Qwen2.5-14B
        --cgroup /sys/fs/cgroup/memory/longqa --gpu 0 --numa-node 1)
files=(--ckv-prefix /opt/ckv-uring --pool-dir /mnt/ssd/qwen-longqa)
python3 "$qa/run.py" "${common[@]}" "${files[@]}" --phase fill --output /tmp/qa-fill
python3 "$qa/run.py" "${common[@]}" "${files[@]}" --phase query --output /tmp/qa-query
```

`--pool-dir` names the exact pool. The original `--ssd-dir` option selects
a parent and appends `qwen-ck` or `deepseek-ck`. For a pool with custom
capacity, use its TP=1 service profile with `--io-config` instead of the
parent. Use `--pool-dir` to override a relocated profile's `storage_path`.

For either CascadeKV backend, put [offline measurements](../../docs/configuration.md#offline-calibration)
in `calibration.json` beside `--io-config`. The runner copies the file beside
the generated `io.json` for each phase. Without a profile or measurements,
it uses 1 MiB chunks capped at one KV block. No phase runs calibration.

### SPDK

Use an [already formatted named store](../../docs/pool.md#prepare-a-named-spdk-store).
Pass a full TP=1 **pool** profile to `--io-config`. Set `"backend": "spdk"`
and `"allow_raw_nvme": true` after verifying the dedicated devices.
The device-only template for `--spdk-profile` lacks the required service
settings. Include capacity, PCI addresses, offset, CPU
placement, read priority and shared memory ID. Omit `store_gib` to use
the recorded size. If specified, it must match. `--pool-name` overrides
the profile's name. For all three phases the runner sets SPDK `read_qd`
to **4** in the effective profile, leaving the input file unchanged.
The runner never formats the store. Both `fill` and `full` refuse to
replace an existing pool. For a pool imported from a matching LongQA run,
use only `query` with its original geometry and cache identity.

```bash
qa=benchmarks/long_doc_qa
common=(--system cascadekv --model qwen --model-dir /models/Qwen2.5-14B
        --cgroup /sys/fs/cgroup/memory/longqa --gpu 0 --numa-node 1)
raw=(--ckv-prefix /opt/ckv-spdk --io-config /etc/ckv/qwen-spdk.json
     --pool-name qwen-longqa)
python3 "$qa/run.py" "${common[@]}" "${raw[@]}" --phase fill --output /tmp/raw-fill
python3 "$qa/run.py" "${common[@]}" "${raw[@]}" --phase query --output /tmp/raw-query
```

The profile selects the backend. You can also pass `--backend spdk` or
`--backend io_uring` to check that it matches. Use `--dry-run` to inspect
the effective profile without accessing the devices. For DeepSeek, change
the model, weights path and pool profile together.

## Run one case

Use the Python environment of the selected **server** to launch `run.py`.
The client needs `openai` and `pandas`. Use `--client-python` with an
absolute interpreter path to run it in a separate environment. The A100
experiment used OpenAI Python 2.8.0 and pandas 3.1.2.

| `--system` | Server environment | Storage and host pool |
| --- | --- | --- |
| `cascadekv` | vLLM 0.18.0 and a matching CascadeKV build under `CKV_PREFIX` | Asynchronous restore. The default file profile uses 512 GiB, QD 32 and 20 GiB staging. SPDK uses a named pool and QD 4. DeepSeek defaults to high-priority scatter. The report records the restore mode used by the worker. |
| `lmcache` | vLLM 0.18.0 with LMCache 0.4.3 | LocalDisk, direct I/O requested, 48 GiB CPU pool |
| `fast_file` | SGLang with HiCache FastFile (tested with 1.0.1) | 32 read workers, write_through, wait_complete, 39 GiB host pool. The wrapper preserves the fractional decimal GB setting and allows for the allocator's 10 GiB reserve. |

Choose a dedicated GPU, quiet storage, `numactl` and an empty,
writable **cgroup v1 memory** leaf delegated to the benchmark user.
The server and metadata processes join that group. The client stays outside.
The runner temporarily sets the group's memory limit to 50 GiB for the
baseline, then the minimum of six RSS + shmem samples plus 50 GiB during
the trial. It restores the previous limit after the services exit.
The original run shared a vLLM baseline between CascadeKV and LMCache.
This runner remeasures it per invocation so cases can run independently.

For a full file-backed run with the default 512 GiB budget, use an existing
SSD parent and a separate output parent. The free-space preflight requires
550 GiB for the default CascadeKV pool or 140 GiB for the other systems. Adjust the following example to the host.
Use the mounted block device name first, then optional RAID members.
For a single SSD, give only the mounted device (or partition).

```bash
qa=benchmarks/long_doc_qa
export CKV_PREFIX=/opt/cascadekv
python3 "$qa/run.py" --model deepseek --system cascadekv \
  --model-dir /models/deepseek-V2-Lite --output /tmp/qa-s3 \
  --ssd-dir /mnt/ssd/qa-s3 --devices md126 nvme9n1 nvme10n1 \
  --cgroup /sys/fs/cgroup/memory/longqa \
  --gpu 0 --numa-node 1 --cores 48 49
```

Repeat with the other systems in their respective environments. For Qwen
use `--model qwen` and change `--model-dir`. The two CPU IDs select the
CascadeKV I/O and snapshot cores. Use short output paths for Unix sockets.
Keep results off the measured disk and choose fresh parents for a repeat.

## Verify results

CascadeKV cases require `ckv-meta` to stay alive until engine shutdown
and then exit with status zero. An early exit, a failed snapshot or a
forced kill fails the case. Inspect `meta.log` for details. The runner
writes neither `result.json` nor a successful sibling `.rc` in these cases.

For every system, the runner stops the services, restores the original
cgroup memory limit and releases the group lock before validating the
results. After it writes `result.json`, it atomically publishes the
sibling `.rc` containing `0`. Treat a missing marker as an incomplete
run even if logs or a result file exist.

Each successful case writes `result.json`, logs, per-request usage, prompt
hashes and resource counters for the phases it ran. Full runs also write
CSV timings. Split runs record committed counts before and after the run.
Fill reports warmup and drain times. Query reports TTFT, throughput and
elapsed query time without including model loading or the baseline. The report
accepts one or more case directories, including the original retry suffixes.
Keep the sibling `.rc` files. Use a regular Python interpreter without `-O`
so all result checks run.

```bash
python3 benchmarks/long_doc_qa/report.py \
  /tmp/qa-s3/deepseek-ck /tmp/qa-s3/deepseek-lm /tmp/qa-s3/deepseek-sg \
  > /tmp/qa-s3/longqa-results.json
```

Keep the complete run directory. The report reads the phase and device
list from `parameters.json`, the accelerator and GPU model from `launch.json`
and the effective CascadeKV queue depth from `io.json`. The runner records
the staging budget reported by `ckv-meta` in `budget.json`.

The report checks the workload version, request counts, concurrency, input
order and backend settings. TTFT includes server queueing after a client
slot opens. RPS uses the measured query round. P95 uses nearest rank.
CascadeKV records `native_read_bytes` from its restore trace on both
backends. `native_read_GiB_sec` divides this by the entire query duration.
SPDK bypasses Linux block counters, so omit `--devices`. For file storage,
supply `--devices` to also measure Linux sector counters. These checks require more than 1 GiB of reads, a difference under 100 MiB from process
read counters and an exact match with the member sum if supplied.
Other traffic or process churn can invalidate these checks. GPU, host
and page-cache hits remain enabled. Device totals cannot establish that every
request read from disk.

## Source

[run.py](run.py) calls the [runner](runner.py). The [launch plan](launch.py)
is shared by previews and live runs. [Service management](service.py) handles
processes and cgroups, and [phases](phases.py) controls pool creation and
reuse. [report.py](report.py) uses the [result checks](results.py).
See the [host tests](../../tests/README.md#python-tests) for offline coverage.

`long_doc_qa.py` comes from LMCache 0.4.3 (commit `7f326118a`,
`benchmarks/long_doc_qa/long_doc_qa.py`, [Apache 2.0](../../LICENSE)).
The only functional edit escapes percent signs in help text. The original
file SHA-256 was `a998c801937023d804d2293da314e39fc71e6b68ecedccde5e3b11adeb251d6c`.
The wrapper records the file digest in `parameters.json`. Compare only
runs with the same script digest.
