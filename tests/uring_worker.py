# SPDX-License-Identifier: Apache-2.0
"""Use a new file pool for both the write and post-restart read phases."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def run(meta, worker):
    cores = sorted(os.sched_getaffinity(0))
    if len(cores) < 2:
        raise RuntimeError("two CPU IDs are required")
    owner = 48 if 48 in cores else cores[0]
    with tempfile.TemporaryDirectory(prefix="ckv-pool-") as root:
        root = Path(root)
        config = root / "io.json"
        config.write_text(json.dumps(dict(
            backend="io_uring", storage_path=str(root / "files"),
            block_bytes=48 << 20, capacity=4, ranks=1,
            cores=[owner], snapshot_core=next(c for c in cores if c != owner),
            read_priority=True, read_qd=32, snapshot_interval_ms=5000,
        )))
        for phase in ("init", "write", "recover", "evict", "verify"):
            # Reopen the same snapshots under different runtime limits.
            if phase in ("recover", "verify"):
                io = json.loads(config.read_text())
                io["kbudget_mib"] = 2 if phase == "recover" else 0
                config.write_text(json.dumps(io))
            sock = root / f"{phase}.sock"
            proc = subprocess.Popen([meta, config, sock])
            try:
                for _ in range(500):
                    if sock.exists() or proc.poll() is not None:
                        break
                    time.sleep(.01)
                if not sock.exists():
                    raise RuntimeError("metadata did not start")
                if phase != "init":
                    subprocess.run([worker, config, sock, phase], check=True, timeout=22)
                if phase == "recover":
                    # Simulate losing only the scratch metadata owner. There
                    # are no live workers, and the next phase uses a new socket.
                    proc.kill()
                    if proc.wait(timeout=5) != -9:
                        raise RuntimeError("unexpected crash-test exit")
                    print("PASS simulated owner crash", flush=True)
            finally:
                proc.terminate()
                try:
                    code = proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise
                if code and not (phase == "recover" and code == -9):
                    raise RuntimeError(f"metadata exited with {code}")


if __name__ == "__main__":
    run(*sys.argv[1:])
