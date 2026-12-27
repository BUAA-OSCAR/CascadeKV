# Getting Started

Run the host tests on Linux before starting vLLM. They use host memory
and simulated devices. No GPU, dedicated SSD or model weights are required.

Allow about 30 minutes with dependencies installed. Most of this time
goes to fetching and building SPDK.

## Build and run

The default build needs a C++17 compiler, CMake 3.22+, pkg-config, the
json-c development package, CUDA Toolkit 13 and the SPDK build dependencies.
A host with CANN can use the [Ascend guide](ascend.md) instead.
If you already cloned CascadeKV, start at `git submodule update`.

```bash
git clone --branch fast-ae https://github.com/BUAA-OSCAR/CascadeKV.git
cd CascadeKV
git submodule update --init --recursive
(cd spdk && ./configure --with-shared && make -j8)
export SPDK_ROOT="$PWD/spdk"
export LD_LIBRARY_PATH="$SPDK_ROOT/build/lib:$SPDK_ROOT/dpdk/build/lib:$SPDK_ROOT/isa-l/.libs:$SPDK_ROOT/isa-l-crypto/.libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build --parallel 8
ctest --test-dir build --output-on-failure --no-tests=error
```

Look for `100% tests passed`. The tests cover prefix matching, snapshots,
Blobstore, transfer scheduling and KVCache restores. The example targets
A100. Choose the CUDA architecture for your GPU when building for deployment.

## What the tests cover

| Tests | Checks |
| --- | --- |
| `metadata`, `index` | Shared prefix lookup, concurrent users and index recovery |
| `blobstore`, `snapshot` | Blob mappings and recovery from incomplete writes |
| `transfer`, `restore`, `worker` | Page mappings, chunk transfers and completion ordering using host buffers |

The destructive `ckv-roundtrip` hardware test is excluded from CTest.

## Next steps

- [Serve Qwen2.5-14B with SPDK](quickstart.md). Reuse the SPDK build above.
- [Run on a mounted filesystem with io_uring](io_uring.md).
- [Verify one Ascend NPU with vLLM-Ascend](ascend.md).

After installing the connector with vLLM, run `python tests/test_connector.py`
from the repository root. It uses `build/ckv-meta-test`. For MLA debugging,
`CASCADEKV_DEVICE_TRACE=1` enables CUDA timing in the native transfer
profiler. Leave it off for performance comparisons.
