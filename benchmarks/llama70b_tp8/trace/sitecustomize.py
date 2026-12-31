# SPDX-License-Identifier: Apache-2.0
import os
import struct
import threading
import time

if os.getenv("L8_READ_TRACE") and hasattr(os, "readv"):
    _original = os.readv
    _state = threading.local()

    def _readv(fd, buffers):
        start = time.monotonic_ns()
        n = _original(fd, buffers)
        end = time.monotonic_ns()
        if n >= 1024 * 1024:
            if getattr(_state, "pid", None) != os.getpid():
                _state.pid = os.getpid()
                _state.file = open(  # noqa: SIM115 - one unbuffered file per reader thread
                    os.path.join(
                        os.environ["L8_READ_TRACE"], f"readv-{os.getpid()}.bin"
                    ),
                    "ab",
                    buffering=0,
                )
            _state.file.write(struct.pack("<3q", n, start, end))
        return n

    os.readv = _readv
if os.getenv("L8_READ_TRACE"):
    import functools
    import importlib.machinery as _mach
    import queue
    import sys

    def _install_transfer_trace(mod):
        cls = mod.L2TransferEngine
        orig = cls.submit_host_to_device
        work = queue.SimpleQueue()

        def collect(dev):
            mod.torch.cuda.set_device(dev)
            with open(
                os.path.join(os.environ["L8_READ_TRACE"], f"h2d-{os.getpid()}.bin"),
                "ab",
                buffering=0,
            ) as f:
                while True:
                    start, returned, tokens, ev = work.get()
                    while not ev.finish_event.query():
                        time.sleep(0.0002)
                    now = time.monotonic_ns()
                    duration = (
                        round(ev.start_event.elapsed_time(ev.finish_event) * 1000000)
                        if ev.timing_enabled
                        else 0
                    )
                    f.write(struct.pack("<5q", tokens, start, now, returned, duration))

        running = False

        @functools.wraps(orig)
        def submit(self, transfers, *args, **kwargs):
            nonlocal running
            if not running:
                threading.Thread(
                    target=collect, args=(mod.torch.cuda.current_device(),), daemon=True
                ).start()
                running = True
            start = time.monotonic_ns()
            ev = orig(self, transfers, *args, **kwargs)
            work.put(
                (
                    start,
                    time.monotonic_ns(),
                    len(transfers[0].host_indices) if transfers else 0,
                    ev,
                )
            )
            return ev

        cls.submit_host_to_device = submit

    class _TransferTraceLoader(_mach.SourceFileLoader):
        def exec_module(self, mod):
            super().exec_module(mod)
            _install_transfer_trace(mod)

    class _TransferTraceFinder:
        def find_spec(self, fullname, path=None, target=None):
            if fullname != "sglang.srt.mem_cache.l2_transfer":
                return None
            spec = _mach.PathFinder.find_spec(fullname, path)
            if spec and isinstance(spec.loader, _mach.SourceFileLoader):
                spec.loader = _TransferTraceLoader(fullname, spec.origin)
            return spec

    sys.meta_path.insert(0, _TransferTraceFinder())
