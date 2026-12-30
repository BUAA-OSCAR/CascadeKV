# CascadeKV on Ascend NPU

Run Qwen2.5-14B BF16 on one Ascend NPU with vLLM-Ascend and a dedicated
NVMe SSD. The [verification script](../examples/verify_ascend.py) compares
greedy output tokens across a cold run, a host staging hit and an SSD read.

## 1. Build and install

Use Linux, Python 3.11, a C++17 compiler, CMake 3.22+, pkg-config and
the json-c and [SPDK build dependencies](https://spdk.io/doc/getting_started.html).
Activate vLLM and vLLM-Ascend 0.18.0 with matching PyTorch and `torch_npu`.
Source the CANN environment and run these commands from the repository root.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
python -c 'import torch, torch_npu; print(torch.npu.get_device_name(0))'
git submodule update --init --recursive
(cd spdk && ./configure --with-shared && make -j8)
```

Apply the [SPDK shell exports](spdk.md#set-up-your-shell) in both terminals.
Install the connector once.

```bash
CMAKE_ARGS="-DCASCADEKV_ASCEND=ON" python -m pip install .
python -c 'from cascadekv import _cascadekv as c; assert c.DEVICE == "npu"'
command -v ckv-meta
```

## 2. Configure a pool

**Terminal 1.** This example uses [Qwen2.5-14B weights](https://huggingface.co/Qwen/Qwen2.5-14B).
For other models, use the same generator with the local model directory
and choose a distinct cache namespace. Each layer must expose two
contiguous BF16 tensors, either K and V for GQA or latent KV and RoPE
for MLA. Quantized and NZ layouts are unsupported.

```bash
MODEL=/path/to/Qwen2.5-14B
conf=$(mktemp -d "$HOME/ckv-XXXXXX")
python examples/prepare.py examples/qwen2.5-14b --model-dir "$MODEL" \
  --spdk --output "$conf"
```

CascadeKV derives the block size from `config.json` and TP.
The generated profile uses 20 GiB of staging memory and leaves raw
access disabled. Keep the printed configuration directory for terminal 2.

> [!WARNING]
> Formatting a store can destroy data. Use dedicated, idle, unmounted
> namespaces. Verify the PCI addresses and range before enabling raw access.
> Even with a nonzero offset, CascadeKV uses the first and last 1 MiB of
> each namespace for member metadata.

Follow the [SPDK setup guide](https://spdk.io/doc/system_configuration.html)
to reserve 2 MiB huge pages and grant your account device access.
[Select the SSD and CPU cores](spdk.md#select-the-ssd-and-cpu-cores)
in `$conf/io.json`. Follow the [SPDK store and pool steps](spdk.md#3-start-the-services-for-the-first-time)
through pool selection. Use `--init-device` only on first use of dedicated
devices. On a compatible store, skip formatting and run `ckv-pool create`
only if the named pool is missing. Return here to start the metadata service
in the Ascend environment.

```bash
ckv-meta "$conf/io.json" "$conf/metadata.sock"
```

## 3. Verify KVCache reuse

The [Ascend test drivers](../tests/hardware/ascend/) require an Ascend
environment. See the [test guide](../tests/README.md) for the host suites.

**Terminal 2.** Wait for `CascadeKV metadata ready`. Use the same environment
and SPDK exports, then run the check with a new output directory.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0 PYTHONHASHSEED=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=0
MODEL=/path/to/Qwen2.5-14B
conf=/absolute/path/to/ckv-XXXXXX
out=$(mktemp -d)
python examples/verify_ascend.py "$MODEL" --connector "$conf/connector.json" \
  --sync --out "$out/run"
```

The check disables vLLM prefix caching. It verifies a staging hit, fills
the write window with distinct prefixes, then reads the original prefix
from SSD. A successful run prints `PASS vLLM-Ascend KVCache reuse`.

For this TP=1 example, the 21 staging slots hold 48 MiB each.
Summing `bytes` by `kind` in `$out/run/io.0.csv` gives 1,104 MiB each
for saves (`S`) and writes (`W`), and 96 MiB each for staging hits
(`H`) and SSD reads (`R`). Stop `ckv-meta` after the worker exits.

## Reopen with a different TP size

Follow the [pool restart steps](configuration.md#reuse-a-pool-across-tp-sizes)
with `ASCEND_RT_VISIBLE_DEVICES` set for the target TP. Matching shard counts use
contiguous copies, even if the number of replicas changes. When the shard
count changes, the adapter places the requested GQA heads into each
layer’s K and V tensors. MLA keeps a single compressed
copy on disk. Use separate pools for Ascend and CUDA.

To check head placement on a single NPU, run the synthetic transfer test.
It emulates each rank and verifies the destination bytes for TP 1, 2, 4 and 8.

```bash
cmake -S . -B build/ascend -DCASCADEKV_ASCEND=ON -DBUILD_TESTING=ON
cmake --build build/ascend --target ascend_shard_test -j8
build/ascend/ascend_shard_test
```
