<h1 align="center">
  <img src="docs/assets/cascadekv.png" alt="CascadeKV" width="480">
</h1>

<p align="center">
  Efficiently <ins>Cascad</ins>ing I/O Stages for Fast LLM <ins>KV</ins>Cache Access
</p>

<p align="center">
  <a href="#key-features">Key Features</a> ·
  <a href="docs/getting-started.md">Getting Started</a> ·
  <a href="docs/quickstart.md">Quickstart</a> ·
  <a href="docs/ascend.md">Ascend NPU</a> ·
  <a href="#repository-guide">Repository Guide</a> ·
  <a href="#citation">Citation</a> ·
  <a href="#contact">Contact</a>
</p>

**CascadeKV** stores LLM KVCache on SSDs. Inference engines can reuse
shared prefixes, such as system prompts and conversation history, after
GPU eviction or a service restart.

The submitted paper evaluated CascadeKV integrated with LMCache. This
repository provides a standalone vLLM connector. The standalone implementation
preserves the three core design principles described in Sections 5.2–5.4
while refactoring the integration and storage runtime.
[Compare the two implementations](AE/README.md#implementation-comparison).

## Key Features

- **Asynchronous Chunked I/O Pipeline.** Workers overlap SSD reads through
  [SPDK](spdk) or [io_uring](docs/io_uring.md) with GPU transfers of earlier chunks.
- **Read-Biased I/O Scheduler.** Prefill reads take priority over batched writes
  through hardware weighted round robin on supported NVMe controllers or
  software scheduling with io_uring.
- **KVCache-Native Concurrency Control.** Concurrent requests pin the blocks
  they need while CascadeKV evicts unused blocks in the background.
- **Persistent and Recoverable Shared Prefix Index.** `ckv-meta` shares a
  prefix index across compatible engines on the same host and restores it
  from a durable snapshot after a restart.
- **Native vLLM Integration.** Use [`--kv-transfer-config`](examples/qwen2.5-14b-tp1/connector.json)
  with CUDA or [vLLM-Ascend](docs/ascend.md) for synchronous or asynchronous
  KVCache restores.

## Getting Started

Start with the [host tests](docs/getting-started.md). Allow about 30 minutes
with the build dependencies installed. You can run them without a GPU, SSD
or model weights.

| Next step | Guide |
| --- | --- |
| Serve Qwen2.5-14B with one GPU and one dedicated NVMe SSD | [SPDK quickstart](docs/quickstart.md) |
| Verify KVCache reuse on a mounted filesystem without raw NVMe access | [io_uring](docs/io_uring.md) |
| Verify Qwen2.5-14B on one Ascend NPU | [vLLM-Ascend](docs/ascend.md) |

## Repository guide

The [connector](cascadekv-connector/) passes vLLM requests to the
[C++ core](cascadekv-core/). The scheduler looks up prefixes through
`ckv-meta`. Each GPU worker reads and writes its own KVCache directly.

| Path | What to look for |
| --- | --- |
| [cascadekv-core/](cascadekv-core/) | Shared metadata, index recovery and chunk sizing. |
| [storage/spdk/](cascadekv-core/storage/spdk/) | Direct NVMe access, striping, hardware queue priorities and Blobstore. |
| [storage/io_uring/](cascadekv-core/storage/io_uring/) | Preallocated files, direct I/O, software read priority and A/B snapshots. |
| [cascadekv-core/runtime/](cascadekv-core/runtime/) | Shared prefix matching, read and save plans, staging, chunk scheduling and writeback. |
| [runtime/cuda/](cascadekv-core/runtime/cuda/) and [runtime/ascend/](cascadekv-core/runtime/ascend/) | GPU and NPU backends for KVCache snapshots and host transfers. |
| [cascadekv-connector/](cascadekv-connector/) | vLLM callbacks, GPU and NPU tensor registration, and Python bindings. |
| [spdk/](spdk) | Pinned upstream submodule providing the NVMe driver, DMA memory and Blobstore. |
| [docs/](docs/) | Setup, storage backends and hardware-specific instructions. |
| [examples/](examples/) | `connector.json` configures vLLM integration. `io.json` describes devices, CPU placement and storage geometry. |
| [tests/](tests/) | Host tests, Python connector checks and a destructive [NVMe hardware test](tests/nvme_roundtrip.cpp). |
| [CMakeLists.txt](CMakeLists.txt) and [pyproject.toml](pyproject.toml) | Native build targets, Python packaging and the vLLM version. |
| [AE/](AE/) | [Claims and runtimes](AE/README.md#claims-and-expected-runtimes), experiment drivers and baseline patches. |

## Citation

If you use CascadeKV in your research, please cite our FAST '27 paper.

```bibtex
@inproceedings{yang2027cascadekv,
  title     = {{CascadeKV}: Efficiently Cascading {I/O} Stages for Fast {LLM} {KVCache} Access},
  author    = {Xinchen Yang and Xiaojian Liao and Xuzhao Liu and Xiongwei Zhu and Jiashun Suo and Yuanqiu Lv and Liang Wang and Limin Xiao},
  booktitle = {Proceedings of the 25th USENIX Conference on File and Storage Technologies (FAST '27)},
  year      = {2027}
}
```

## Contact

- Xinchen Yang — [yxcc@buaa.edu.cn](mailto:yxcc@buaa.edu.cn)
- Xiaojian Liao — [liaoxj@buaa.edu.cn](mailto:liaoxj@buaa.edu.cn) — [liaoxiaojian.github.io](https://liaoxiaojian.github.io/)

## License

CascadeKV is licensed under the [Apache License 2.0](LICENSE).
[SPDK and its dependencies](spdk/LICENSE) retain their own licenses.
