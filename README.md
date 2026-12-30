<h1 align="center">
  <img src="docs/assets/cascadekv.png" alt="CascadeKV" width="480">
</h1>

<p align="center">
  Efficiently <ins>Cascad</ins>ing I/O Stages for Fast LLM <ins>KV</ins>Cache Access
</p>

<p align="center">
  <a href="#key-features">Key Features</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/configuration.md">Configuration</a> ·
  <a href="#benchmarking">Benchmarking</a> ·
  <a href="#citation">Citation</a> ·
  <a href="#contact">Contact</a>
</p>

**CascadeKV** saves the attention keys and values (the KV cache) for prompt
prefixes on SSDs. When a new request starts with a familiar system prompt
or conversation history, vLLM can reuse those results after GPU eviction
or a service restart.

## Key Features

- **High SSD Bandwidth Utilization.** During ShareGPT inference, CascadeKV
  reached **91%** of the drives' sequential read bandwidth.
- **High I/O Overlap.** SSD reads overlapped with **92.9%** of CPU-to-GPU
  copy time on ShareGPT and **98.6%** on the offline vLLM benchmark.
- **Fast Crash Recovery.** In a test with nearly **1 TiB** of cached data,
  the first lookup succeeded **352 ms** after launching the metadata service.
- **Flexible Deployment.** Supports SPDK, io_uring, NVIDIA GPUs, [AMD MI210 with io_uring or SPDK](docs/hip.md) and Ascend NPUs.

## Quickstart

Run **Qwen2.5-14B** with vLLM 0.18.0. For one Ascend NPU, follow the
[vLLM-Ascend guide](docs/ascend.md). For one AMD MI210, follow the
[HIP guide](docs/hip.md) for io_uring or SPDK. For one NVIDIA GPU, choose a storage
backend below to verify cache reuse after a restart.

| Your storage | Start here |
| --- | --- |
| A writable directory on a mounted SSD | [io_uring quickstart](docs/io_uring.md#quickstart) |
| A dedicated NVMe SSD whose contents you can erase | [SPDK quickstart](docs/spdk.md#quickstart) |

For SGLang on CUDA, see the [external linker guide](docs/sglang.md).

For SPDK, [check device ownership](docs/pool.md#device-ownership-and-member-records)
before binding SSDs. Use `--init-device` only on first use of dedicated devices.
To add a model to a formatted store, [create a named pool](docs/pool.md#create-a-pool-for-each-model).
To move cached prefixes between io_uring and SPDK, see
[Copy and verify](docs/pool.md#copy-and-verify).

## Benchmarking

Run the [offline vLLM benchmark](benchmarks/README.md#run-the-offline-benchmark)
or [ShareGPT replay](benchmarks/README.md#run-sharegpt) with
[Qwen2.5-14B](examples/qwen2.5-14b/README.md) or
[DeepSeek-V2-Lite](examples/deepseek-v2-lite/README.md).
Compare CascadeKV, LMCache Disk and Mooncake SSD using the same requests.
For CascadeKV on AMD, use [`--rocm`](benchmarks/README.md#run-on-amd-gpus)
for either workload or the [Long Doc QA runner](benchmarks/long_doc_qa/README.md#mi210).

To populate a pool once and run queries against it later, see
[Long Doc QA](benchmarks/long_doc_qa/README.md#fill-once-and-reuse-the-pool).

See [benchmark results](benchmarks/results.md) for measured bandwidth and
the hardware and workload settings behind the numbers.

## Development

The [test guide](tests/README.md) covers host regression tests, the two
storage backends and manual hardware checks. The [pool tools](tools/pool/)
ship with each backend. See [pool management](docs/pool.md) for usage.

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
[SPDK and its dependencies](https://github.com/spdk/spdk/blob/a2f2a0b2794366fe1e42b97061782aae25119457/LICENSE) retain their own licenses.
