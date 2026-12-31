# SGLang external linker

SGLang 1.0.1 can load `cascadekv.sglang.CascadeKVLinker` through its
[dynamic linker factory](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/mem_cache/unified_cache/linker_factory.py).
The plugin needs no SGLang source changes or vLLM installation.

Use CUDA, BF16, 256-token pages and one tensor-parallel group. The linker
supports full attention with separate K/V tensors or a fused MLA pool.
Keep the default radix cache. Hybrid attention, speculative draft pools,
pipeline parallelism and context parallelism are outside this integration.

[Build](#build-and-verify) · [Serve](#start-a-server) · [Verify reuse](#verify-a-cache-hit) · [Shutdown](#shut-down-with-spdk)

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

**Terminal 1.** Generate a dedicated [io_uring profile](io_uring.md#2-configure-the-cache)
or [SPDK profile](spdk.md#2-configure-the-cache).
For the io_uring build above, start the service with the following command.

```bash
"$b/install/bin/ckv-meta" "$conf/io.json" "$conf/metadata.sock"
```

Use the same storage backend for the service and the extension. For SPDK,
[prepare the named pool](spdk.md#3-start-the-services-for-the-first-time)
before starting the service. Keep SGLang and vLLM in separate pools.
SGLang reads the linker settings below directly.

**Terminal 2.** After `CascadeKV metadata ready`, repeat the environment
exports for your build. Set `MODEL` and `conf` to the absolute paths for
the model and profile directory. Match `--tp-size` to `ranks` in `io.json`.
Use a different `cache_namespace` when changing weights.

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
  --host 127.0.0.1 --port 30000 --tp-size 1 --dtype bfloat16 --page-size 256 --attention-backend triton \
  --enable-unified-cache-external-linker \
  --unified-cache-external-linker-backend dynamic \
  --unified-cache-external-linker-config "$linker"
```

## Verify a cache hit

**Terminal 3.** With a fresh pool, send a prompt containing two full
256-token pages and one extra token.

```bash
python3 - <<'PYREQ' | curl -fsS http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' --data-binary @-
import json
print(json.dumps({"input_ids": [42] * 512 + [43],
                  "sampling_params": {"temperature": 0, "max_new_tokens": 1}}))
PYREQ
```

Wait for a completed snapshot. [Stop the server](#shut-down-with-spdk)
before stopping `ckv-meta`. Restart both with the same configuration and
send this prompt as the first request. Check `meta_info.cached_tokens`
in the reply and confirm a restore in the worker logs. A repeated request
to a running server can hit the GPU radix cache. The cached token count
alone does not measure SSD traffic.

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
