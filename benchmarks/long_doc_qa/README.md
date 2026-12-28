# Long Doc QA (S3)

Run a single-GPU, BF16, TP=1 comparison over streaming HTTP completions.
This is a separate entry point from the offline vLLM runner. Each invocation
starts a local service without external KV storage to measure memory, stops
it, then starts the selected system and runs one trial.

| Model | Documents | Measured requests |
| --- | ---: | ---: |
| `qwen` (Qwen2.5-14B) | 16 | 32 |
| `deepseek` (DeepSeek-V2-Lite) | 100 | 200 |

The client sends five short requests, warms each document once, waits for
writes to settle and queries each document twice in random order (seed 0).
It keeps up to four requests in flight with 16 output tokens at most.
The length parameter is 32,768. The prompt also includes a document ID, so
the actual input token count can differ. The server context limit is 33,024.

## Preview

From the repository root with Python 3.10+ on Linux, preview both service
commands, generated configuration and client arguments without GPU access,
weights or storage allocation.

```bash
qa=benchmarks/long_doc_qa
python3 "$qa/run.py" --model deepseek --system cascadekv --dry-run
```

## Run one case

Use the Python environment of the selected **server** to launch `run.py`.
The client needs `openai` and `pandas`. Use `--client-python` with an
absolute interpreter path to run it in a separate environment. The A100
experiment used OpenAI Python 2.8.0 and pandas 3.1.2.

| `--system` | Server environment | Storage and host pool |
| --- | --- | --- |
| `cascadekv` | vLLM 0.18.0 and an installed CascadeKV io_uring build under `CKV_PREFIX` | QD 32, 48 GiB staging, asynchronous restore. DeepSeek defaults to high-priority CUDA scatter. The report records the restore mode used by the worker. |
| `lmcache` | vLLM 0.18.0 with LMCache 0.4.3 | LocalDisk, direct I/O requested, 48 GiB CPU pool |
| `fast_file` | SGLang with HiCache FastFile (tested with 1.0.1) | 32 read workers, write_through, wait_complete, 39 GiB host pool. The wrapper preserves the fractional decimal GB setting and allows for the allocator's 10 GiB reserve. |

Choose a dedicated GPU, a quiet mounted SSD, `numactl` and an empty,
writable **cgroup v1 memory** leaf delegated to the benchmark user.
The server and metadata processes join that group. The client stays outside.
The runner temporarily sets the group's memory limit to 50 GiB for the
baseline, then the minimum of six RSS + shmem samples plus 50 GiB during
the trial. It restores the previous limit after the services exit.
The original run shared a vLLM baseline between CascadeKV and LMCache.
This runner remeasures it per invocation so cases can run independently.

Use an existing SSD parent and a separate output parent. Each case creates
fresh subdirectories and leaves them in place. All backends use a 512 GiB
disk budget. The free-space preflight requires 550 GiB for CascadeKV or
140 GiB for the other systems. Adjust the following example to the host.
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

Each successful case writes `result.json`, client and server logs, CSV
timings, per-request usage, prompt hashes and resource counters. The report
accepts one or more case directories, including the original retry suffixes.
Keep the sibling `.rc` files. Use a regular Python interpreter without `-O`
so all result checks run.

```bash
python3 benchmarks/long_doc_qa/report.py \
  /tmp/qa-s3/deepseek-ck /tmp/qa-s3/deepseek-lm /tmp/qa-s3/deepseek-sg \
  > /tmp/qa-s3/longqa-results.json
```

The report checks the workload version, request counts, concurrency, input
order and backend settings. TTFT includes server queueing after a client
slot opens. RPS uses the measured query round. P95 uses nearest rank.
SSD bytes come from the device's sector counter during queries. The report
requires more than 1 GiB of reads, a difference under 100 MiB from process
read counters and an exact match with the member sum if supplied.
Other traffic or process churn can invalidate these checks. GPU, host
and page-cache hits remain enabled. Device totals cannot establish that every
request read from disk.

## Source

`long_doc_qa.py` comes from LMCache 0.4.3 (commit `7f326118a`,
`benchmarks/long_doc_qa/long_doc_qa.py`, [Apache 2.0](../../LICENSE)).
The only functional edit escapes percent signs in help text. The original
file SHA-256 was `a998c801937023d804d2293da314e39fc71e6b68ecedccde5e3b11adeb251d6c`.
The wrapper records the current file digest in `parameters.json`. Verify
historical and new runs separately because their script digests differ.
