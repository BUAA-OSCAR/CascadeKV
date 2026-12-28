# CascadeKV experiments

Run the experiments from the repository root. Install the
[baseline dependencies](patches/) for the backends you plan to use.

## Implementation comparison

[![Figures 7 and 8 compare prefill latency, TPOT and bandwidth for the submitted and standalone CascadeKV implementations](images/cascadekv_comparison.png)](images/cascadekv_comparison.pdf)

**Submitted** shows the LMCache-integrated implementation evaluated in the
paper. **Camera-ready** shows the standalone vLLM connector used by these
scripts. Both implement the chunked I/O pipeline, read-biased scheduling
and concurrency control described in Sections 5.2–5.4. The refactor changes
the vLLM integration and storage runtime.

The [full-resolution chart (PDF)](images/cascadekv_comparison.pdf) covers
all three workloads, including the private Coding Agent trace.

| Setting | Submitted | Camera-ready (standalone) |
| --- | --- | --- |
| CascadeKV | LMCache integration described in the submission | Native vLLM connector and C++ runtime |
| KVCache loading | Synchronous | Synchronous |
| vLLM `async_scheduling` | Enabled for CascadeKV and all baselines | Disabled for CascadeKV and all baselines |
| GDS buffer per GPU | 8 GiB | 12 GiB to accommodate cuFile buffers |

Only aggregate results are available for the submission. The camera-ready
runs for Figures 7–8 used TP2, BF16, eager execution, GPU prefix caching,
25 GiB of private staging per rank and 1 MiB chunks. In our latest
two-GPU, four-SSD [calibration](Figure7-8/README.md#block-and-chunk-sizes),
all three models selected **2 MiB**. See also [DeepSeek block alignment](Figure7-8/README.md#deepseek-block-alignment).

In the camera-ready evaluation, CascadeKV had lower mean TPOT than both
LMCache (Disk) and Mooncake in all nine model–workload combinations.
On the vLLM benchmark, disabling asynchronous scheduling may have contributed
to [higher TPOT across all five systems](Figure7-8/README.md#tpot-on-the-vllm-benchmark).
For DeepSeek, we suspect that requests waiting together in long-context
batches contributed to the [6.75% increase in mean prefill latency](Figure7-8/README.md#deepseek-prefill-on-the-vllm-benchmark).

On ShareGPT, mean prefill latency fell by 35–60% for CascadeKV and 20–55%
for the LMCache-based baselines compared with the submission. The C++
refactor may benefit short prompts by reducing Python calls and metadata
overhead. These runs cannot separate its effect from changes to the
evaluation setup.

With the same connector across stages, [Figure 9](Figure9/) shows a
20.52–49.66% reduction in prefill latency from `base` to `full` on the
public workloads.

## Claims and expected runtimes

Budget **17–21 hours** for all public figure runs. Estimates use earlier
sequential runs on two A100 80 GB GPUs and four PM1743 SSDs.
They exclude setup, downloads and storage-mode changes.

The public scripts for Figures 7–9 cover the vLLM benchmark and ShareGPT.
The Coding Agent trace is private and cannot be released.

| Figure and driver | Claim | What to compare | Estimated wall time |
| --- | --- | --- | --- |
| [1](Figure1/) · [run.sh](Figure1/run.sh) | End-to-end bandwidth falls below SSD read bandwidth. | In `summary.csv`, divide SSD → GPU bandwidth by SSD → CPU bandwidth. We measured 54.84% for Direct and 17.26% for Mooncake. | 3–6 min for all four cases |
| [2](Figure2/) · [run.py](Figure2/run.py) | Writes interfere with reads under ShareGPT. | Compare `mean_read_GB_s` in `summary.json`. Expect higher read bandwidth in replay and zero replay write bytes. | 2–4 min for both passes |
| [7](Figure7-8/) · [run.py](Figure7-8/run.py) | Lower prefill latency than Disk and Mooncake. | Compare mean prefill and TPOT for matching inputs in `prefill.csv`. | 5–30 min per case, 5–7 h for 30 cases |
| [8](Figure7-8/README.md#figure-8-bandwidth) · [same run](Figure7-8/run.py) | Higher E2E bandwidth than Disk and Mooncake. | Compare `ssd_gib_s` and `e2e_gib_s` in `bandwidth.csv` for the same phase. | Included in Figure 7 |
| [9](Figure9/) · [run.py](Figure9/run.py) | Full reduces prefill latency relative to Base. | Inspect `vs_base_pct` and `vs_previous_pct` in `prefill.csv` for all four stages. | 5–20 min per stage, 4–5 h for 24 cases |
| [10](Figure10/) · [run.py](Figure10/run.py) | Intermediate chunks can outperform a single whole-block transfer. | For the original two-SSD RAID0 setup, use `--drives 2`. Compare `speedup_vs_whole` across chunk sizes for each block in `summary.json`. | 2–4 min for 1, 2 and 4 SSDs |
| [11](Figure11/) · [run.py](Figure11/run.py) | Impact of eviction on foreground read bandwidth in CascadeKV and Disk. | Compare mean, P50 and P99 bandwidth loss in `fig11-1mib-summary.csv`. Each pair uses 1 MiB reads and 16 MiB/s of background writes, with eviction enabled in one run. | 8–9 h for 100 pairs per point across both backends |

**Scope.** Figures 7 and 8 share 3 models × 2 public workloads × 5 backends.
Figure 9 uses 3 models × 2 public workloads × 4 stages.

Each range spans the three models. The first two columns of results cover
vLLM, ShareGPT and the private Coding Agent trace (nine cases). The last
column uses the same camera-ready runs for vLLM and ShareGPT only (six cases).
The camera-ready ranges are new measurements from the standalone implementation
and will replace the submitted paper values.

| Figure and metric | Submitted, all three | Camera-ready, all three | Camera-ready, public only |
| --- | ---: | ---: | ---: |
| 7 · Prefill reduction vs Disk | 4.9–50.1% | 14.2–41.5% | 14.2–28.6% |
| 7 · Prefill reduction vs Mooncake | 8.0–64.9% | 33.4–73.8% | 33.4–54.8% |
| 8 · E2E bandwidth vs Disk | 1.18–4.71× | 1.88–2.21× | 1.88–2.21× |
| 8 · E2E bandwidth vs Mooncake | 3.19–46.32× | 2.77–3.60× | 2.77–3.60× |
| 9 · Prefill reduction, Full vs Base | 24.70–53.04% | 20.52–49.66% | 20.52–49.66% |

**Mooncake in Figure 8.** For the camera-ready runs, we shifted more of
the [50 GiB per rank](Figure7-8/README.md#tp2-memory-budgets) to Mooncake Store
(38 GiB) and limited each SSD bucket to one key. On DeepSeek × ShareGPT,
Mooncake's E2E bandwidth rose from 0.348 to 6.895 GiB/s and CascadeKV's
from 16.12 to 21.47 GiB/s. This narrowed the ratio from 46.32× to 3.11×.
Both systems changed between evaluations.

Figure 10 isolates a single block. [Figure 11](Figure11/) collects 100 valid pairs per backend at
each of seven concurrency levels.

**Comparison.** Require exact request counts and matching inputs across
backends. Use the [output checks](#validate-the-output) for Figures 1, 2,
10 and 11. Figure 11 allows ±5% around the target write rate. For noisy
performance comparisons, repeat the affected cases three times and report
the median and range. If the difference changes sign, report it as
inconclusive. Use the ranges above for context.

Figures 3–6 illustrate the design. The [functional guide](functional.md)
maps Sections 5.2–5.5 to the source code.

### Functional checks

| Check | What to verify | Estimated time |
| --- | --- | --- |
| [Getting Started](../docs/getting-started.md) | All host tests pass without dedicated hardware. | About 30 min including the build |
| [io_uring](../docs/io_uring.md#persistent-pools) | A valid functional check of writes, recovery and prefix reuse on a mounted filesystem without raw NVMe access. | 5–10 min |
| [SPDK](#verify-spdk-on-two-gpus-and-four-ssds) | 90 requests and physical reads on both ranks. | 10–15 min, one Figure 7–8 case |
| [Ascend NPU](../docs/ascend.md) · [verify-ascend.sh](../examples/qwen2.5-14b-tp1/verify-ascend.sh) | Check identical tokens and transfer counts with Qwen2.5-14B, one NPU and one SSD. | Allow 2–5 min |

Use SPDK for the paper's NVMe scheduling and performance experiments.

## Prepare the host

Use a Linux host with a CUDA 13 development environment, Python 3.12,
the [build prerequisites](../docs/quickstart.md), numactl, jq, ripgrep
and util-linux. Keep results, model weights and the input trace **outside**
the experimental array. Pick a new output root for each run.

### Example environment

Run these commands in Bash after replacing the paths and checking GPU
and CPU placement on your host. Figures 1 and 2 use GPUs 0 and 1 by
default. Figure 10 uses the first GPU in the list.

```bash
export OUT=$(mktemp -d "$HOME/cascade-results.XXXXXXXX")
export MODEL=/path/to/Qwen2.5-14B
export AE_GPUS=0,1
export AE_NUMA_NODE=0 AE_CORE_MASK=0x1
export AE_IO_MASK=0x3 AE_SNAPSHOT_CORE=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 PYTHONHASHSEED=0
export RAID_MOUNT=/path/to/raid0
export RAID_MD=/dev/md0
```

Use `numactl --hardware` to choose a NUMA node and set `AE_CORE_MASK`
to a single available CPU on that node for the SPDK benchmarks.
For RAID0, set `RAID_MOUNT` to the mount point and `RAID_MD` to the
corresponding Linux MD device.

### Storage setup

> [!WARNING]
> Raw writes can destroy existing data. Use four dedicated SSDs and
> verify every PCI address in [bdev.json](bdev.json) and [Figure 11](Figure11/io.json).
> For Figures 7–9 and 11 the [driver](ckv_service.py) starts its own
> `ckv-meta --recreate-blobstore` for each CascadeKV case. This destroys
> the prior pool. Keep the [Quickstart](../docs/quickstart.md) pool
> separate and stop any service using the benchmark drives.

Replace each `YOUR_NVME_BDF_*` with a distinct scratch SSD address.
Reserve 2 MiB hugepages on the selected NUMA node. Bind the SSDs to a supported
SPDK driver before the native runs. Only one benchmark may use the drives.

## Build the native dependencies

Follow the [Quickstart](../docs/quickstart.md) to build SPDK and export
the library path. From the repository root, run

```bash
export SPDK_ROOT="$PWD/spdk"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCASCADEKV_BENCHMARKS=ON
cmake --build build -j 8
```

Figures 1 and 10 run SPDK as the current user. If device permissions require
sudo, set `AE_SUDO=1` and use trusted builds. Set `CUDA_HOME` for a
nonstandard CUDA installation.

## Figures 7–9

Install the connector with `python -m pip install '.[vllm]'` and follow the
[baseline instructions](patches/). Check that `ckv-meta` is on `PATH`.
Choose two GPUs and three CPU cores on the same NUMA node. Set `AE_IO_MASK`
to the two worker cores and `AE_SNAPSHOT_CORE` to the third. If omitted,
the service core defaults to the core after the highest set bit in the mask.
The driver reserves the same three cores across backends. Figures 7–9 use
synchronous KVCache restore and synchronous vLLM scheduling for every case.
Figures 7–8 enable vLLM GPU prefix caching. [Figure 9](Figure9/) disables
it in all four stages to isolate KVCache reuse from host memory and SSDs.
The stages are cumulative. Only `full` overlaps chunked SSD reads with GPU
copies within each restore.

Figures 7–9 use 25 GiB of private staging per rank. For TP2, reserve
56 GiB of 2 MiB hugepages on the selected NUMA node to leave space for
shared buffers and SPDK.
Each rank uses up to 512 GiB of SSD space plus Blobstore metadata.
Supply model weights and dataset files separately. See [Figures 7–8](Figure7-8/)
and [Figure 9](Figure9/) for commands. Use `--dry-run` to inspect generated
profiles without starting services. For a live CascadeKV run, check
`ckv-meta.log` in the case directory.

Full runs in Figures 7–9 calibrate before inference on the fresh pool.
The service prewrites nonzero data, scans full-stripe reads at QD 4 and
records the five-round mean for each size. It keeps the contiguous range
around the peak where aggregate SSD bandwidth reaches at least 95% of
that peak. The service rounds the target from §5.2 (Eqs. 6–8) up to the
smallest measured size in this range that meets the target. If the target
exceeds the range, the service uses its largest size. The last
chunk may be shorter.
Keep `io.json.calibration.json` and `ckv-meta.log` with the results.
To repeat a case, use a new `OUT`. The driver preserves existing case directories.

[Figure 10](Figure10/) uses one GPU and one outstanding chunk read (QD 1).
The default sweep runs 1, 2 and 4 SSDs separately.

### Verify SPDK on two GPUs and four SSDs

[verify_spdk.py](verify_spdk.py) runs only the CascadeKV case of Figures 7–8
with Qwen2.5-14B and 90 locally generated vLLM requests (100,000 input tokens
each). Apply the [vLLM patch](patches/README.md#figures-79). No other
backends or datasets are needed. Use the [example environment](#example-environment)
and set `MODEL` to the `Qwen2.5-14B` directory.

```bash
export MODEL_ROOT="$(dirname "$MODEL")"
python AE/verify_spdk.py --dry-run
```

The default is a preview. **The live command recreates the pool on all four
SSDs.** Check [bdev.json](bdev.json), GPU placement and hugepages first.

```bash
python AE/verify_spdk.py --allow-raw-nvme
```

`PASS` requires 90 completed requests, SSD reads on both ranks and positive
SSD and end-to-end bandwidth. To check a saved run without touching the SSDs,
run `python AE/verify_spdk.py --check-only "$OUT/7-8/qwen2.5/vllm/cascadekv"`.

## Run by storage mode

1. In SPDK mode, run the Figure 1 reference, CascadeKV in Figures 7–8,
   all of Figure 9, Figure 10 and the CascadeKV arm of Figure 11 separately.
2. With four disks mounted as a dedicated RAID0 filesystem, run the other
   three Figure 1 cases, Figure 2, the Disk, GDS and Mooncake arms of
   Figures 7–8 and the Figure 11 Disk arm. The CPU baseline can run in either mode. For the paper's
   storage layout, use ext4 with `noatime` and 128 KiB RAID stripes.
3. Run the report commands for Figures 1, 7–8 and 11. A partial run keeps its
   raw data. Do not combine rows across configurations.

Use the same `OUT` across both modes. The two groups can also use separate
sets of equivalent drives.

## Validate the output

Run `python tests/test_prefill.py` to check the prefill drivers offline.
Without NumPy, only the `--recompute` test is skipped.
Run `python AE/check.py "$OUT"` after completing Figures 1, 2, 10 and 11.
It recomputes both bandwidth reports, checks the ShareGPT intervals and
recomputes the chunk medians from every recorded repetition. No storage
service or GPU is used for this step.
