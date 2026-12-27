# SPDX-License-Identifier: Apache-2.0
"""Run on one idle CUDA GPU with TMPDIR on a private O_DIRECT filesystem."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def run(build, layout):
    cores = sorted(os.sched_getaffinity(0))
    with tempfile.TemporaryDirectory(prefix="ckv-v3-") as tmp:
        root = Path(tmp)
        pool = root / "pool"
        path = root / "io.json"
        mla = layout.startswith("deepseek")

        def session(tp, phase, key, calibrated=False):
            config = dict(backend="io_uring", storage_layout=layout,
                          storage_path=str(pool), capacity=4, ranks=tp,
                          block_bytes=7962624 if mla else (48 << 20) // tp,
                          cores=cores[:tp], snapshot_core=cores[2],
                          auto_calibrate=False, read_priority=True)
            if calibrated:
                config["chunk_sizing"] = dict(
                    ssd_gib_s=8, h2d_gib_s=16, control_us=0.25,
                    dseq_kib=128, ssd_count=2, stripe_kib=128)
            path.write_text(json.dumps(config))
            sock = root / f"{phase}-{key}-{tp}.sock"
            owner = subprocess.Popen([build / "ckv-meta", path, sock])
            try:
                for _ in range(500):
                    if sock.exists() or owner.poll() is not None:
                        break
                    time.sleep(0.01)
                assert sock.exists()
                subprocess.run([build / "portable_gpu_test", path, sock, phase, key],
                               check=True, timeout=30)
                assert sum(p.stat().st_size for p in (pool / "data").glob("*.dat")) == (
                    4 * (7962624 if mla else 48 << 20))
            finally:
                owner.terminate()
                assert owner.wait(timeout=10) == 0

        print(layout, flush=True)
        session(1, "write", "a")
        session(1, "read", "a", True)
        if layout == "native-v3":
            return
        session(2, "read", "a", True)
        session(2, "skip", "a")
        session(2, "write", "b", True)
        session(1, "read", "b")
        session(2, "partial", "c")
        session(1, "miss", "c")
        if mla:
            session(2, "mismatch", "d")
            session(1, "miss", "d")
        session(1, "read", "a")


if __name__ == "__main__":
    for mode in ("native-v3", "qwen2.5-14b-v3", "deepseek-v2-lite-v3"):
        run(Path(sys.argv[1]).resolve(), mode)
