<h1 align="center">
  <img src="docs/assets/cascadekv.png" alt="CascadeKV" width="480">
</h1>

<p align="center">
  Efficiently <ins>Cascad</ins>ing I/O Stages for Fast LLM <ins>KV</ins>Cache Access
</p>

<p align="center">
  <a href="#key-features">Key Features</a> ·
  <a href="#benchmarking-results">Benchmarking Results</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#learn-more-about-cascadekv">Learn More</a> ·
  <a href="#citation">Citation</a> ·
  <a href="#contact">Contact</a>
</p>

**CascadeKV** stores the attention keys and values (KV cache) of prompt
prefixes on SSDs. When a prompt repeats, vLLM or SGLang can reuse the
saved prefix after GPU eviction or a service restart. Compatible deployments
can also reuse the same model's cache after a change in storage or GPU count.

## Key Features

- **High SSD bandwidth utilization.** When restoring a long prefix, CascadeKV
  keeps multiple reads in flight. As each read finishes, it can issue the
  next without waiting for the whole batch.
- **Overlapped SSD reads and GPU transfers.** As soon as a chunk reaches
  host memory, CascadeKV can copy it to the GPU while the SSD reads the
  rest of the KV block.
- **Portable KV cache.** Reuse cached prefixes for the same model across
  compatible GPUs and tensor-parallel configurations. Move file pools
  between filesystems or copy them offline between io_uring and SPDK.
- **Read priority during inference.** CascadeKV can prioritize requests
  for cached prefixes over background writes to reduce restore delays.
- **Fast crash recovery.** After a restart, CascadeKV restores the index
  from the latest completed snapshot and loads KV data on demand.
- **Flexible deployment.** CascadeKV supports io_uring and SPDK storage
  and runs on NVIDIA, AMD and Iluvatar GPUs as well as Ascend NPUs.

## Benchmarking Results

We ran Llama-3.3-70B on eight A100 GPUs and four Samsung PM1743 SSDs.
Each system answered the same 90 cached prompts, with 32,768 input tokens
and 16 output tokens per request.

| System | SSD read (GiB/s) | E2E restore (GiB/s) | Mean prefill (ms) | Mean TPOT (ms/token) | Query time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CascadeKV SPDK | 26.63 | 26.63 | 57.87 | 50.92 | 34.58 |
| CascadeKV io_uring | 26.63 | 26.63 | 63.19 | 56.52 | 34.67 |
| LMCache Disk | 24.18 | 23.65 | 16,369.29 | 122.87 | 42.27 |
| Mooncake SSD | 18.92 | 15.03 | 31,845.38 | 157.04 | 76.96 |
| SGLang HiCache FastFile | 16.97 | 15.88 | 2,207.59 | 1,049.38 | 64.51 |

See [benchmark details and full results](benchmarks/llama70b_tp8/README.md).

## Quickstart

Choose the guide for your inference engine, hardware and storage.

| Engine | Hardware | Storage | Guide |
| --- | --- | --- | --- |
| vLLM | NVIDIA GPU | Mounted SSD | [io_uring quickstart](docs/io_uring.md#quickstart) |
| vLLM | NVIDIA GPU | Dedicated NVMe SSD | [SPDK quickstart](docs/spdk.md#quickstart) |
| vLLM | AMD MI210 | io_uring or SPDK | [HIP setup](docs/hip.md) |
| vLLM (Iluvatar build) | Iluvatar BI-V150 | io_uring | [COREX setup](docs/corex.md) |
| vLLM-Ascend | Ascend NPU | SPDK | [Ascend setup](docs/ascend.md) |
| SGLang | NVIDIA GPU | io_uring or SPDK | [SGLang linker](docs/sglang.md) |

## Learn More About CascadeKV

- [FAST '27 paper](https://www.usenix.org/conference/fast27/presentation/yang-xinchen) — Explore CascadeKV’s core design and techniques.
- [Configuration](docs/configuration.md) — Set cache capacity, allocate host memory and choose CPU cores.
- [Cache reuse](docs/cache_reuse.md) — Restart a service, [change TP](docs/configuration.md#reuse-a-pool-across-tp-sizes) or move a cache to another host.
- [Pool management](docs/pool.md) — Create, copy, verify and repair pools offline.
- [Benchmarks](benchmarks/README.md) — Run offline vLLM, ShareGPT or Long Doc QA and compare results.
- [Testing](tests/README.md) — Run regression tests and verify your setup on real hardware.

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
- Xiaojian Liao — [liaoxj@buaa.edu.cn](mailto:liaoxj@buaa.edu.cn)

## License

CascadeKV is licensed under the [Apache License 2.0](LICENSE).
[SPDK and its dependencies](https://github.com/spdk/spdk/blob/a2f2a0b2794366fe1e42b97061782aae25119457/LICENSE) retain their own licenses.
