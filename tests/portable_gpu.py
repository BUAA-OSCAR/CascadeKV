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

        def session(tp, phase, key, calibrated=False, scatter=False):
            config = dict(backend="io_uring", storage_layout=layout,
                          storage_path=str(pool), capacity=4, ranks=tp,
                          block_bytes=7962624 if mla else (48 << 20) // tp,
                          cores=cores[:tp], snapshot_core=cores[tp],
                          auto_calibrate=False, read_priority=True)
            if scatter:
                config["mla_batch_dma"] = False
            if mla and tp == 2:
                config["mla_read_pool_mib"] = 8  # force reuse of one slot
            if phase in ("bounded", "async", "multi") or (layout.endswith("page-v4") and tp == 2):
                config["staging_gib"] = 1
            if phase in ("async", "multi"):
                del config["mla_read_pool_mib"]  # exercise automatic shared pool sizing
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
                command = [build / "portable_gpu_test", path, sock, phase, key]
                subprocess.run(command, check=True, timeout=60)
                if mla and tp == 2 and phase == "write":
                    # Reuse rank 0's published slot before a restart.
                    subprocess.run([*command[:-2], "staged", key], check=True, timeout=60)
                if (layout == "qwen2.5-14b-page-v4" and (phase, key, tp) == ("read", "1", 2)
                        or mla and (phase, key, tp) == ("read", "a", 2)):
                    # With no owner restart, the next lookup must claim new
                    # fences and read the block again after both GPUs retire.
                    subprocess.run(command, check=True, timeout=60)
                assert sum(p.stat().st_size for p in (pool / "data").glob("*.dat")) == (
                    4 * (7962624 if mla else 48 << 20))
            finally:
                owner.terminate()
                assert owner.wait(timeout=10) == 0

        print(layout, flush=True)
        if layout == "qwen2.5-14b-page-v4":
            # Store four writer layouts in the same pool. Each run restarts
            # ckv-meta, so restoring a stage hit cannot mask bad SSD bytes.
            sizes = [int(t) for t in os.getenv("CKV_TEST_TPS", "1,2,4,8").split(",")]
            for writer in sizes:
                session(writer, "write", str(writer))
            for reader in sizes:
                for writer in sizes:
                    session(reader, "read", str(writer))
                    session(reader, "skip", str(writer), True)
            return
        session(1, "write", "a")
        session(1, "read", "a", True)
        if layout == "native-v3":
            return
        session(2, "read", "a", True)
        session(2, "skip", "a")
        session(2, "write", "b", True)
        session(1, "read", "b")
        if mla:
            session(2, "read", "b")
            session(2, "overflow", "b")
            session(2, "bounded", "b")
        session(2, "partial", "c")
        # Only the primary is required to complete an MLA write.
        session(1, "read" if mla else "miss", "c")
        if mla:
            session(2, "multi", "b")
            session(2, "async", "b")
            # Read the same pool using the original scatter fallback.
            session(1, "read", "b", scatter=True)
        session(1, "read", "a")


if __name__ == "__main__":
    for mode in ("qwen2.5-14b-page-v4", "native-v3", "qwen2.5-14b-v3", "deepseek-v2-lite-v3"):
        run(Path(sys.argv[1]).resolve(), mode)
