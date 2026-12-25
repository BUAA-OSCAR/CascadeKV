# Baseline builds

Run the commands from the CascadeKV repository root. Use a clean checkout
of each baseline you need and set its source directory before applying patches.

The experiments use Python 3.12, PyTorch 2.10.0 with CUDA 13.0,
[vLLM 0.18.0](https://github.com/vllm-project/vllm/commit/bcf2be96120005e9aea171927f85055a6a5c0cf6)
(`bcf2be96120005e9aea171927f85055a6a5c0cf6`) and Transformers 4.57.1.

## LMCache

Use upstream [LMCache v0.4.3](https://github.com/LMCache/LMCache/tree/v0.4.3) (`7f326118a2f1afc7801988dd02e3055bdf21ef6b`).
Set `LMCACHE_ROOT` to the checkout directory. Enable
`extra_config.retrieve_fine_profile` for Figure 1 and disable it for
Figures 2 and 11.

```bash
git -C "$LMCACHE_ROOT" apply --check "$PWD/AE/patches/lmcache-v0.4.3.patch"
git -C "$LMCACHE_ROOT" apply "$PWD/AE/patches/lmcache-v0.4.3.patch"
python -m pip install --no-build-isolation -e "$LMCACHE_ROOT"
export PYTHONPATH="$LMCACHE_ROOT:${PYTHONPATH:-}"
python -c 'import lmcache; print(lmcache.__file__)'
```

## Figures 7–9

Apply the patch to the vLLM 0.18.0 checkout used by all workloads. It logs
per-request timing for ShareGPT and keeps prompt cache counters consistent
when a preempted request resumes with a different external hit count.
Use the matching vLLM binaries.

```bash
git -C "$VLLM_ROOT" apply "$PWD/AE/patches/vllm-v0.18.0.patch"
export PYTHONPATH="$VLLM_ROOT:${PYTHONPATH:-}"
```

For Mooncake SSD, build the Mooncake release below and enable SSD offload
in the LMCache v0.4.3 connector. Apply the Mooncake patch on top of
`lmcache-v0.4.3.patch`. The LMCache patches record read and GPU
transfer intervals when the Figures 7–8 driver sets `AE_BANDWIDTH_DIR`.
GDS uses a 12 GiB registered GPU buffer per rank with the CPU cache and
cuFile compatibility mode disabled. The patch selects the GDS allocator
in this configuration.

```bash
git -C "$LMCACHE_ROOT" apply "$PWD/AE/patches/lmcache-mooncake-ssd.patch"
```

## SGLang (Figure 1) and Mooncake (Figures 1 and 7–8)

Set `SGLANG_ROOT` and `MOONCAKE_ROOT` to the corresponding checkout directories.
Use separate Mooncake builds for Figure 1 and Figures 7–8.

For **Figures 7–8**, apply only the io_uring instrumentation to a clean
v0.3.13 checkout and rebuild Mooncake. Use the upstream transfer path.
The driver enables `MOONCAKE_URING_READ_METRICS` and clears the Figure 1
local copy settings. Startup checks for the io_uring instrumentation before
submitting the workload.

```bash
git -C "$MOONCAKE_ROOT" apply --include='mooncake-store/src/uring_file.cpp' \
  "$PWD/AE/patches/cascadekv_mooncake.patch"
```

For **Figure 1**, point `MOONCAKE_ROOT` at a second clean checkout and apply
the full patches below. Only this driver enables local staging copies.

| Component | Release tag | Upstream commit (SHA-1) |
| --- | --- | --- |
| SGLang | [`v0.5.9`](https://github.com/sgl-project/sglang/releases/tag/v0.5.9) | `bbe9c7eeb520b0a67e92d133dfc137a3688dc7f2` |
| Mooncake | [`v0.3.13`](https://github.com/kvcache-ai/Mooncake/releases/tag/v0.3.13) | `e5598b0992cc258b06d22f24d875480e8931a28e` |

```bash
git -C "$SGLANG_ROOT" apply "$PWD/AE/patches/sglang-base.patch" &&
git -C "$SGLANG_ROOT" apply "$PWD/AE/patches/cascadekv_sglang.patch"

git -C "$MOONCAKE_ROOT" apply "$PWD/AE/patches/cascadekv_mooncake.patch"
```

Build the SGLang runtime and the Mooncake Python package, master and
client from the patched sources. Install the executables in the active
environment's `bin` directory and export `SGLANG_ROOT` before running Figure 1.
