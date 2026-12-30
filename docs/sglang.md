# SGLang external linker

SGLang 1.0.1 can load `cascadekv.sglang.CascadeKVLinker` through its
[dynamic linker factory](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/mem_cache/unified_cache/linker_factory.py).
The plugin needs no SGLang source changes or vLLM installation.

Use CUDA, BF16, 256-token pages and one tensor-parallel group. The linker
supports full attention with separate K/V tensors or a fused MLA pool.
Keep the default radix cache. Hybrid attention, speculative draft pools,
pipeline parallelism and context parallelism are outside this integration.

## Build and verify

Use the [io_uring prerequisites](io_uring.md#1-build-and-install) and a
separate Python environment for SGLang. The example targets an A100.

```bash
python -m pip install 'sglang==1.0.1' 'pybind11>=2.12'
b="$PWD/build/sglang"
cmake -S . -B "$b" -DCKV_STORAGE_BACKEND=io_uring -DCASCADEKV_PYTHON=ON \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release
cmake --build "$b" -j4
cmake --install "$b" --prefix "$b/install"
cp cascadekv-connector/cascadekv/*.py "$b/install/cascadekv/"
export PYTHONPATH="$b/install${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$b/install/cascadekv${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python tests/connector/test_sglang.py
CUDA_VISIBLE_DEVICES=0 python tests/hardware/cuda/sglang_linker.py "$b/install/bin/ckv-meta" 1
```

For TP2, use `CUDA_VISIBLE_DEVICES=0,1` and pass `2` as the last argument.
The host test checks out-of-order prefetch completions and rejected submissions.
The GPU test uses synthetic tensors and a temporary file pool. It checks TP
reservation failures, ordered offload acknowledgements, staging hits, a shortened
prefix and bitwise recovery into nonconsecutive pages after restarting `ckv-meta`.
Overlapping MLA reads share one physical read. A later read can issue new
I/O after the last reader has released the shared window.

## Start a server

Generate a dedicated `io.json` and start `ckv-meta` using the
[io_uring configuration steps](io_uring.md#2-configure-the-cache) or the
[SPDK guide](spdk.md). Build the extension and service for the same storage
backend. Use a separate pool for each framework because their prefix keys
and device page layouts differ.

In a second terminal, repeat the shell exports above. Set `MODEL` and
`conf` to the same absolute paths used for the service. The TP size must
match `ranks` in `io.json`. Change `cache_namespace` when changing weights.

```bash
linker=$(cat <<JSON
{
  "linker_module_path": "cascadekv.sglang",
  "linker": "CascadeKVLinker",
  "load_mode": "prefetch",
  "prefetch_policy": "wait_complete",
  "linker_extra_config": {
    "io_config": "$conf/io.json",
    "metadata_socket": "$conf/metadata.sock",
    "cache_namespace": "qwen2.5-14b-bf16-v1"
  }
}
JSON
)
CUDA_VISIBLE_DEVICES=0 python -m sglang.launch_server --model-path "$MODEL" \
  --tp-size 1 --dtype bfloat16 --page-size 256 --attention-backend triton \
  --enable-unified-cache-external-linker \
  --unified-cache-external-linker-backend dynamic \
  --unified-cache-external-linker-config "$linker"
```

SGLang owns prefix matching and device page allocation. Each rank pins
storage only after allocation and completes the prefetch after its GPU
copies finish. Rank 0 reserves write slots for the group. CascadeKV handles
snapshots, staging, eviction, chunked reads and persistence.

## Shut down with SPDK

Stop admitting requests and let active requests finish. Keep `ckv-meta`
running until the linker has drained its transfers and released the SPDK
secondary on every rank. Killing the scheduler first can leave the primary
reporting `process ... terminated unexpected`.

**HTTP server.** For a normal shutdown, send `SIGTERM` to the server process
and wait for it to exit before stopping `ckv-meta`. SGLang 1.0.1 asks the
scheduler to release its resources on this path. Leave forced shutdown off.

To detach explicitly while the server is still running, set
`SGLANG_ADMIN_API_KEY` before launch and use the same secret in the client.
Without an admin key SGLang rejects this operation with HTTP 403.

```bash
curl --fail-with-body -X DELETE \
  -H "Authorization: Bearer ${SGLANG_ADMIN_API_KEY}" \
  http://127.0.0.1:30000/unified-cache/external-linker
```

Check for `"success": true`. If the scheduler is busy, retry after outstanding
work finishes.

**Python Engine.** The installed CascadeKV wheel registers an SGLang plugin
that detaches the linker before synchronous `engine.shutdown()` and context
manager exit. If you set `SGLANG_PLUGINS`, include `cascadekv`. For the
unpackaged CMake build above, register the hook once before SGLang loads
plugins, at the start of the application.

```python
from cascadekv.sglang_shutdown import register

register()
```

If the engine runs on an active asyncio loop, detach on that loop first.
The synchronous hook cannot block its own running loop.

```python
from cascadekv.sglang_shutdown import detach

await detach(engine)
engine.shutdown()
```

The hook retries busy replies for up to 30 seconds. On failure it logs the
error and lets SGLang terminate its processes. Forced termination cannot
guarantee that pending writes reach storage.
