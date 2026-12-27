# Ascend NPU

Verify Qwen2.5-14B BF16 with vLLM-Ascend on one NPU and one dedicated NVMe
SSD. The [verification script](../examples/qwen2.5-14b-tp1/verify-ascend.sh)
checks cold inference, reuse from host staging and a read from SPDK after
the staging slots have been reclaimed.

## 1. Build

Use Linux, Python 3.11, a C++17 compiler, CMake 3.22+, pkg-config, jq and
the SPDK and json-c development dependencies. Activate an environment with
vLLM and vLLM-Ascend 0.18.0, matching PyTorch and `torch_npu`, and source
the CANN environment. Run from the repository root.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
python -c 'import torch, torch_npu; print(torch.npu.get_device_name(0))'
git submodule update --init --recursive
(cd spdk && ./configure --with-shared && make -j8)
export SPDK_ROOT="$PWD/spdk"
export LD_LIBRARY_PATH="$SPDK_ROOT/build/lib:$SPDK_ROOT/dpdk/build/lib:$SPDK_ROOT/isa-l/.libs:$SPDK_ROOT/isa-l-crypto/.libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CMAKE_ARGS="-DCASCADEKV_ASCEND=ON" python -m pip install .
python -c 'from cascadekv import _cascadekv as c; assert c.DEVICE == "npu"'
```

The Ascend adapter supports contiguous FP16 or BF16 tensor pairs for GQA
and MLA. Quantized and NZ layouts are unsupported. For other models, set
`block_bytes` to the size of 256 tokens of KVCache across all layers on
one rank.

## 2. Start an empty SPDK pool

> [!WARNING]
> Raw writes can destroy data. Use a dedicated scratch SSD and verify its PCI
> address before enabling raw access. Keep Ascend and CUDA pools separate.

Follow [Configure storage](quickstart.md#2-configure-storage) to create
`$conf/io.json` and `$conf/connector.json` from the TP1 templates. Set the
worker and snapshot cores on the NPU's NUMA node. Allow 25 GiB of private
staging, 1 GiB of shared staging and SPDK overhead in 2 MiB hugepages.
Keep the 48 MiB block size and QD 4. Set `read_priority` to `false` if
the SSD lacks WRR. Leave CUDA auto-calibration off.

In terminal 1, start the metadata service on a fresh, zeroed range.

```bash
ckv-meta "$conf/io.json" "$conf/meta.sock"
```

Wait for `CascadeKV metadata ready`. The first connection should report
zero recovered blocks. A previous run can leave the prompt cached, so use
a fresh pool for each independent check.

## 3. Run the check

In terminal 2, activate the same environment and repeat the CANN, SPDK
and NPU exports. Set `conf` to the directory printed during storage setup.
Use local [Qwen2.5-14B weights](https://huggingface.co/Qwen/Qwen2.5-14B).
Choose a new output directory outside the experimental SSD.

```bash
MODEL=/path/to/Qwen2.5-14B
conf=/path/from/storage-setup
out=$(mktemp -d)
set -o pipefail
bash examples/qwen2.5-14b-tp1/verify-ascend.sh "$MODEL" "$conf/connector.json" "$out/run" \
  2>&1 | tee "$out/ascend.log"
```

The launcher uses TP1, eager execution, 128-token vLLM pages and synchronous
restore. It disables vLLM's device prefix cache so the repeated prompt
must load its prefix through CascadeKV. The [test](../tests/ascend_vllm.py)
compares all eight greedy output tokens across the three passes. Four
intervening prompts replace the original host copies while keeping the
prefix in the index.

Expect `PASS vLLM-Ascend SPDK NVMe`. Verify the totals in `$out/run/io.0.csv`
by summing `bytes` for each `kind`.

| Kind | Operation | Expected total |
| --- | --- | ---: |
| `S` | Save from the NPU to staging | 1,440 MiB |
| `W` | Write to SPDK | 1,440 MiB |
| `H` | Restore from host staging | 96 MiB |
| `R` | Read from SPDK | 96 MiB |

Stop `ckv-meta` after the worker exits. These checks establish correct
KVCache reuse. They do not measure SSD bandwidth.
