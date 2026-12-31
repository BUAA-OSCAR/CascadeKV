# Llama-3.3-70B SSD restore benchmark

[Benchmark results](../results.md) · [Reference run](#reference-run) · [Host setup](#1-prepare-the-host) · [CascadeKV](#2-run-cascadekv) · [Other systems](#3-run-the-other-systems)

How long does it take to answer 90 requests when the prompts are already
cached? This offline benchmark fills the cache once, clears GPU prefix
state and submits the same 90 **distinct** prompts together. The regular
[offline runner](../README.md#run-the-offline-benchmark) repeats 30 prompts
three times. Use this directory to reproduce the larger working set.

## Reference run

One unprofiled Query per system at CascadeKV commit `763e4cc`. Each input
has 32,768 tokens and produces exactly 16 tokens. All five runs have the same
ordered prompt digest. Latencies are arithmetic means over 90 requests. Query time
covers the entire batch, excluding Fill, initialization and model loading.

| System | SSD GiB/s | E2E GiB/s | Prefill ms | TPOT ms/token | TTFT s | Query s | SSD GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CascadeKV SPDK | 26.63 | 26.63 | 57.87 | 50.92 | 16.80 | 34.58 | 900.00 |
| CascadeKV io_uring | 26.63 | 26.63 | 63.19 | 56.52 | 16.61 | 34.67 | 900.00 |
| LMCache Disk | 24.18 | 23.65 | 16,369.29 | 122.87 | 28.01 | 42.27 | 900.00 |
| Mooncake SSD | 18.92 | 15.03 | 31,845.38 | 157.04 | 54.86 | 76.96 | 801.06 |
| SGLang HiCache FastFile | 16.97 | 15.88 | 2,207.59 | 1,049.38 | 35.55 | 64.51 | 892.97 |

**Compare Query time and TTFT across systems first.** vLLM measures Prefill
from first scheduling to first token. With asynchronous CascadeKV restores,
time spent waiting for external KV before scheduling is outside that
interval. The LMCache integrations load synchronously. SGLang reports
`prefill_latency` from forward entry to prefill completion, excluding
earlier storage prefetch wait. Prefill ratios across these paths do not
measure compute speedup. TPOT averages the 15 intervals after the first
token. SGLang uses `(e2e_latency - first_token_latency) / 15`.

SSD bandwidth divides bytes read by the union of active read intervals
across all ranks. E2E restore bandwidth uses the same bytes and the union
of reads and corresponding host-to-device transfers. Each interval counts
once even when ranks overlap. Both rates exclude idle gaps. Their displayed
values for CascadeKV agree after rounding. Neither divides by Query time.
See [report.py](report.py) and [shared accounting](../common/bandwidth.py).

The four vLLM paths reported 32,767 cached tokens per request. FastFile
reported 32,512 from storage and zero from GPU or host cache. Mooncake
kept its in-memory store available between phases. The SSD byte counts therefore differ.
The run checks input identity and output length. Generated tokens were
not identical across configurations. No diagnostic repeats or Nsight
timings are included.

Print the [recorded results](reference.json) without a GPU from the
repository root with Python and NumPy.

```bash
python -m benchmarks.llama70b_tp8.report
```

## 1. Prepare the host

- Use eight idle A100 80 GB GPUs and four dedicated Samsung PM1743 drives.
  The reference used NUMA node 1 for CPU and memory, with no OS-level CPU
  isolation. The file runs used ext4 on a four-drive RAID0 with 128 KiB
  chunks. SPDK used the same physical drives in a separate run.
- Keep results and model weights outside the test drives. Allow 1 TiB of SSD
  data plus overhead per retained cache. Use a fresh directory per system.
  The scripts do not format, rebind or clear drives. Reconfiguring raw
  devices for RAID destroys the SPDK store. Save any required data before
  changing storage. Separate equivalent devices can be used with disclosure.
- Use Linux, Bash, numactl, Python 3.12 and NumPy. For CascadeKV, install
  the matching [SPDK](../../docs/spdk.md) or [io_uring](../../docs/io_uring.md)
  build with vLLM 0.18.0. Ensure `ckv-meta` and the Python connector come
  from the same build. The reference reserved 192 GiB of huge pages for
  SPDK and allowed unlimited locked memory. Check limits and disk activity
  before each run.
- For LMCache and Mooncake, install PyYAML and the
  [instrumented builds](../README.md#prepare-the-environment) of
  LMCache 0.4.3 and Mooncake 0.3.13. Use SGLang 1.0.1 in a separate
  environment for FastFile. Keep the same local model for every system.

From the repository root, set these variables in each environment. Replace
the example paths and device name. Keep `OUT` for all five runs.

```bash
export MODEL=/models/Llama-3.3-70B-Instruct
export OUT="$PWD/build/llama70b-run01"
export DISK=/mnt/raid0/my-bench
export DEVICE=md127
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_NUM_THREADS=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ulimit -Sn 65536
mkdir -p "$OUT"
nvidia-smi
numactl --hardware
run_tp8() {
  numactl --cpunodebind=1 --membind=1 python -m benchmarks.llama70b_tp8.run "$@" --model "$MODEL" --out "$OUT"
}
```

## 2. Run CascadeKV

Copy the templates for the backends you need. Set `model_config` to the
absolute path of the local model's `config.json`. Adjust the eight I/O CPUs
and snapshot CPU to match your topology. Both profiles set `read_qd=4`
per rank, `read_priority=false` and a 1 TiB pool. Leaving `staging_gib`
unset gives the TP group [160 GiB of staging memory](../../docs/configuration.md#set-the-host-memory-budget).
Keep `calibration.json` out of the profile directory to reproduce 1 MiB
transfers. Check the metadata logs after startup.

```bash
cp benchmarks/llama70b_tp8/{spdk,io_uring}.json "$OUT/"
```

**SPDK.** Use a prepared store on dedicated drives. Follow the
[SPDK setup](../../docs/spdk.md) before creating a new named pool. Replace
the PCI placeholders, match the store offset and set `allow_raw_nvme` to
`true` only after checking device ownership. Use a unique empty pool.
Run the create command once. The benchmark starts and stops `ckv-meta`.

```bash
ckv-pool list --config "$OUT/spdk.json"
ckv-pool create --config "$OUT/spdk.json"
run_tp8 spdk fill --profile "$OUT/spdk.json"
run_tp8 spdk query --profile "$OUT/spdk.json"
```

**io_uring.** In the io_uring environment, set `storage_path` to a dedicated
empty directory on the mounted filesystem. Verify the mount before writing.

```bash
findmnt -T "$DISK"
df -h "$DISK"
run_tp8 io_uring fill --profile "$OUT/io_uring.json"
run_tp8 io_uring query --profile "$OUT/io_uring.json"
```

Both paths restart the engine and metadata service between phases. Query
checks that 11,520 committed KV blocks were recovered. Each rank in the
reference read 112.5 GiB. The worker uses BF16, TP 8, eager execution,
90% GPU memory, 64 maximum sequences, 33,024 context tokens, vLLM block
size 16, greedy decoding and no weight offload. vLLM asynchronous scheduling
is disabled and CascadeKV asynchronous restore is enabled.

## 3. Run the other systems

Use an existing writable `DISK` on the selected device. Each cache
subdirectory below must be new. Ensure ports 50051, 8005 and 9003 are free
for the Mooncake services. Run one command at a time.

```bash
run_tp8 lmcache both --cache "$DISK/lmcache-01" --device "$DEVICE"
run_tp8 mooncake both --cache "$DISK/mooncake-01" --device "$DEVICE"
```

These runs keep the connector alive across phases, wait for disk writes
to settle and reset the vLLM GPU prefix cache. Each rank has 20 GiB of
host memory. Mooncake splits this into 4 GiB for LMCache, 14 GiB for
the store and 1 GiB each for the client and offload buffers. Both use
256-token chunks and disable asynchronous loading.

Switch to the SGLang environment and repeat the shell setup from step 1.

```bash
run_tp8 fastfile fill --cache "$DISK/fastfile-01" --device "$DEVICE"
run_tp8 fastfile query --cache "$DISK/fastfile-01" --device "$DEVICE"
```

FastFile uses buffer-only host memory (21 decimal GB per rank, about
156.46 GiB total), 256-token pages, direct transfers, 32 read workers,
Triton attention and 8,192-token prefill chunks. It restarts the engine
and requests page-cache eviction for its own KV files before Query.
The [Query hook](trace/sitecustomize.py) records large `readv` calls and
observes H2D completion with CUDA events. This hook is scoped to the
FastFile worker and its children.

## 4. Check the results

```bash
python -m benchmarks.llama70b_tp8.report "$OUT"
python -m benchmarks.llama70b_tp8.report "$OUT" --json > "$OUT/summary.json"
```

The report checks both phases against the deterministic prompt generator
and validates the transfer traces. It accepts a subset of completed systems.
Keep `fill/`, `query/`, worker traces, profiles and logs together. Check
`cached_tokens_per_request` and `read_gib` against the reference before
comparing rates. A run with a partial cache, missing traces or different
GPU cache state needs separate interpretation. To repeat the full
experiment, use a new output root and fresh pools and cache paths.
