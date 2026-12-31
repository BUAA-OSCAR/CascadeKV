# Testing CascadeKV

| What to check | Start here | Resources |
| --- | --- | --- |
| Metadata, transfer logic and pool copies | [Native tests](#native-tests) | Host build and simulated storage |
| Connector, examples, documentation and reports | [Python checks](#python-tests) | Python environment for the selected suite |
| Actual device copies | [Hardware checks](#hardware-checks) | An idle accelerator and a matching build |
| SPDK writes and recovery on physical drives | [Manual NVMe check](#manual-nvme-check) | Dedicated scratch pool and idle GPUs |

For a running service, verify a [cache hit after restart](../docs/cache_reuse.md#verify-reuse-at-the-destination).
For latency and bandwidth measurements, use the [benchmark runners](../benchmarks/README.md).

Run commands from the repository root on Linux. [CMakeLists.txt](CMakeLists.txt)
registers native tests by label. Binaries stay in the build root so the pool
drivers can find their helpers. Python suites use unittest discovery.

| Directory | Coverage |
| --- | --- |
| [core](core/) and [support](support/) | Metadata, index, worker, shard and transfer tests with shared fixtures |
| [storage/spdk](storage/spdk/) and [storage/io_uring](storage/io_uring/) | Backend tests, simulated devices and the dual-mode io_uring worker driver |
| [pool](pool/) | Offline copies, directory recovery and metadata checks |
| [connector](connector/) | vLLM connector and profile integration |
| [benchmarks](benchmarks/) | Configuration, bandwidth, [vLLM Benchmark](benchmarks/test_vllm_benchmark.py), [ShareGPT](benchmarks/test_sharegpt.py), reports and Long Doc QA |
| [docs](docs/) | Local links, script paths and example syntax |
| [hardware](hardware/) | Manual CUDA, HIP, Ascend and raw NVMe checks |

## Native tests

Follow the build prerequisites and shell setup for [SPDK](../docs/spdk.md#1-build-and-install)
and [io_uring](../docs/io_uring.md#1-build-and-install). Build the SPDK
submodule and install pybind11 for the connector. The commands target an A100.
Adjust [the architecture](../docs/configuration.md#choose-the-gpu-architecture)
as needed. Use a writable `TMPDIR` on a filesystem that supports direct I/O
and has room for temporary test images.

```bash
s="$PWD/build/spdk-tests"
u="$PWD/build/uring-tests"
cmake -S . -B "$s" -DCKV_STORAGE_BACKEND=spdk -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release -DCASCADEKV_VLLM=ON
cmake --build "$s" -j4
ctest --test-dir "$s" --output-on-failure

cmake -S . -B "$u" -DCKV_STORAGE_BACKEND=io_uring -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release \
  -DCKV_POOL_SPDK_TEST_DIR="$s"
cmake --build "$u" -j4
ctest --test-dir "$u" --output-on-failure
```

Use `ctest --test-dir "$u" -L pool --output-on-failure` for the three
cross-backend tests alone. These use temporary files and a simulated SPDK
device. To test io_uring alone, omit `-DCKV_POOL_SPDK_TEST_DIR` in a fresh
build. Other labels are `core`, `spdk` and `io_uring`.

Run `ctest --test-dir "$s" -R '^metadata_socket$' --output-on-failure`
or substitute `"$u"` for the io_uring build. The [socket tests](core/metadata_socket.py)
restart the service after `SIGKILL`, race two restarts and verify that
live listeners, replaced paths, unrelated files and unsafe locks survive.
They use an in-memory SPDK test device or a temporary io_uring pool.

The `metadata` test uses a local peer to stall a second lookup batch
through the five-second RPC timeout and to return an invalid ticket count.
It checks that neither cleanup nor another RPC reuses the failed session.
The `uring` test opens a 40-file sparse pool under a 24-descriptor limit,
queues 40 concurrent reads and rejects an equal-sized file replacement.
The `uring_relocate` and `pool_roundtrip` tests check pool UUID validation
and recovery after a directory move. The pool tests also verify that
invalid snapshot tags and unsupported directories are rejected without
rewriting them.

The `index` test covers 1,024 and 1,025 blocks, prefix gaps and lease
cleanup across several messages. The `uring_shared_timeout` test pauses
a reader for 30 seconds, then checks that a late completion is safe.
The SPDK tests check that service startup and calibration reject format
requests. They cover first-use initialization, optional zero scans, default
preservation of tail data, UUID-confirmed replacement, dry runs and discard.
The cross-backend tests copy both page and MLA data through a named pool.
These tests use temporary files or memory and require no raw devices.

Run `python3 tests/pool/pool_members.py build/spdk-tests` to test four sparse
namespaces with real SPDK striping and member records. The test verifies
range overlaps, member subsets, wrong order, stale UUIDs, damaged mirrors,
generation rollback, mandatory membership and isolation of adjacent stores.
During replacement it interrupts the helper after each of 32 member writes
(four drives, four records, two phases) and checks the store UUID and its
neighbor after recovery. It compares allocated extents before and after
rejected commands, including duplicate targets and misplaced mkfs options.

Both backends test [offline calibration](../docs/configuration.md#offline-calibration),
the 1 MiB fallback, invalid files and reuse after configuration changes.
The [io_uring GPU test](../docs/io_uring.md#verify) in `offline` mode runs
the real calibrator, then starts the service with GPU devices hidden.

## Python tests

Use Python 3.10+ with NumPy. Set `CKV_TEST_META` to the SPDK test executable
to include the native trace check. The Long Doc QA client test needs OpenAI
and pandas. It uses simulated HTTP responses. Documentation checks need
only Python and Bash.

```bash
export CKV_TEST_META="$PWD/build/spdk-tests/ckv-meta-test"
python -B -m unittest discover -s tests/benchmarks -v
python -B -m unittest discover -s tests/docs -v
```

To run all three suites together, use `python -B -m unittest discover -s tests -v`
with the dependencies and environment of all three suites. This excludes hardware tests.

For connector checks use vLLM 0.18.0 and the SPDK build above. Install its
extension and Python modules into an isolated prefix.

```bash
s="$PWD/build/spdk-tests"
cmake --install "$s" --prefix "$s/install"
cp cascadekv-connector/cascadekv/*.py "$s/install/cascadekv/"
CKV_TEST_META="$s/ckv-meta-test" PYTHONPATH="$s/install${PYTHONPATH:+:$PYTHONPATH}" \
  python -B -m unittest discover -s tests/connector -v
```

## Hardware checks

By default CTest runs host checks. The worker mocks use CUDA symbols
and are only built with CUDA. For [HIP](../docs/hip.md), select an idle GPU
and add `-DCKV_TEST_REAL_GPU=ON` when configuring the build to run DMA,
portable transfer and offline calibration checks. With a matching SPDK
test build, the HIP pool round trip uses the real io_uring worker.
Manual HIP tests live in [hardware/hip](hardware/hip/).
The [SPDK malloc test](storage/spdk/spdk_malloc.py) takes a separate
`CASCADEKV_TEST_STORAGE=MALLOC` build directory and uses no physical NVMe.
For real transfers, follow the [io_uring GPU check](../docs/io_uring.md#verify),
[SPDK GPU check](../docs/spdk.md#verify) or [Ascend guide](../docs/ascend.md).
The io_uring worker driver uses `uring_worker_test` for the mock and
`uring_gpu_test` for a physical GPU.

### Manual NVMe check

**Data loss warning.** `ckv-roundtrip` writes fixed test keys to real
storage. Use only a disposable pool on dedicated, unmounted scratch SSDs
whose contents you can erase. CTest excludes this tool.

Use an [SPDK test build](../docs/spdk.md#verify) with GPU support and a
[prepared named pool](../docs/spdk.md#3-start-the-services-for-the-first-time).
Select TP=1 or TP=2 with one visible GPU per rank and room for at least
18 blocks for the default test. Start `ckv-meta` with the matching profile
and socket, then wait for the ready message. Leave vLLM stopped.

```text
build/spdk-tests/ckv-roundtrip [--async] [--staged|--recover] writer.json metadata.sock [reader.json]
```

The default run writes blocks and compares the restored GPU bytes.
Use `--recover` after a snapshot and service restart to read those same
keys. Use `--staged` separately with a fresh pool and a second profile
at the same TP to exercise a host staging hit. Exclude staged hits from
SSD read measurements.
