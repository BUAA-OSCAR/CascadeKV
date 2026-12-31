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

## 3. Start vLLM-Ascend

**Terminal 2.** Wait for `CascadeKV metadata ready`. Use the same CANN
and SPDK environment as terminal 1. Point `conf` at the directory from
step 2. This example serves Qwen2.5-14B on one NPU with 128-token pages.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0 PYTHONHASHSEED=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=0
MODEL=/path/to/Qwen2.5-14B
conf=/absolute/path/to/ckv-XXXXXX
vllm serve "$MODEL" --served-model-name qwen \
  --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 \
  --dtype bfloat16 --enforce-eager --no-async-scheduling \
  --block-size 128 --max-model-len 2048 --max-num-seqs 2 \
  --kv-transfer-config "$(cat "$conf/connector.json")"
```

From another terminal, send the [sample request](spdk.md#4-send-a-request).
Wait for a completed snapshot, stop vLLM and then stop `ckv-meta`.
Reopen the same pool and repeat the request using the [restart check](spdk.md#5-restart-and-check-the-cache-hit)
with the Ascend commands above.

## 4. Verify staging and SSD reads

For a separate hardware check, start `ckv-meta` on a fresh, dedicated
test pool. Leave the HTTP server stopped. The test launches its own engine.
In terminal 2, repeat the environment exports and set `MODEL` and `conf`
to the test configuration.

```bash
out=$(mktemp -d)
python examples/verify_ascend.py "$MODEL" --connector "$conf/connector.json" \
  --sync --out "$out/run"
```

The check disables vLLM prefix caching. It verifies a staging hit, fills
the write window with distinct prefixes, then reads the original prefix
from SSD. A successful run prints `PASS vLLM-Ascend KVCache reuse`.

The script derives the number of prefixes to write from the staging
configuration. Check `$out/run/io.0.csv` for host hits (`H`), SSD reads
(`R`), saves (`S`) and writes (`W`). Stop `ckv-meta` after the worker exits.
See the [Ascend test drivers](../tests/hardware/ascend/) and
[host test guide](../tests/README.md) for further checks.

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
