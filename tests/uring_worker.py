# SPDX-License-Identifier: Apache-2.0
"""Use a new file pool for both the write and post-restart read phases."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def run(meta, worker, mode="default"):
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
        io = json.loads(config.read_text())
        if mode in ("paper", "calibrated"):
            # Synthetic inputs select 512 KiB, or 96 pieces at QD 32.
            io["chunk_sizing"] = dict(ssd_gib_s=8,
                                      h2d_gib_s=16, control_us=0.25,
                                      dseq_kib=128, ssd_count=2, stripe_kib=128)
        elif mode in ("default", "native-v3"):
            io["auto_calibrate"] = False
            if mode == "native-v3":
                io["storage_layout"] = mode
        elif mode != "auto":
            raise ValueError(mode)
        config.write_text(json.dumps(io))
        saved = None
        for phase in ("init", "write", "recover", "evict", "verify"):
            if phase == "write" and mode == "default":
                # A pre-existing fallback pool must never trigger a new probe.
                del io["auto_calibrate"]
                config.write_text(json.dumps(io))
            # Reopen the same snapshots under different runtime limits.
            if phase in ("recover", "verify"):
                io = json.loads(config.read_text())
                if mode in ("paper", "calibrated"):
                    io["chunk_sizing"]["control_us"] = 1 if phase == "recover" else 0.25
                if mode == "native-v3":
                    io["chunk_sizing"] = dict(ssd_gib_s=8, h2d_gib_s=16,
                        control_us=0.25, dseq_kib=128, ssd_count=2, stripe_kib=128)
                # Cross-layer restores must ignore the MLA stream setting.
                io["mla_restore_high_priority"] = phase == "recover"
                io["kbudget_mib"] = (48 if mode == "auto" else 2) if phase == "recover" else 0
                config.write_text(json.dumps(io))
            sock = root / f"{phase}.sock"
            env = os.environ.copy()
            if mode != "auto" or saved:
                # The service must be able to reopen a pool without an available GPU.
                env["CUDA_VISIBLE_DEVICES"] = ""
            before = config.read_bytes()
            # The CLI flag cannot override a complete offline profile.
            flags = ["--auto-calibrate"] if mode in ("paper", "calibrated") and phase == "init" else []
            proc = subprocess.Popen([meta, *flags, config, sock], env=env)
            try:
                for _ in range(1500 if mode == "auto" else 500):
                    if sock.exists() or proc.poll() is not None:
                        break
                    time.sleep(.01)
                if not sock.exists():
                    raise RuntimeError("metadata did not start")
                assert config.read_bytes() == before
                profile = root / "files" / "calibration.json"
                if mode != "auto":
                    assert not profile.exists()
                else:
                    data = profile.read_bytes()
                    record = json.loads(data)
                    assert record["chunk_bytes"] and record["block_bytes"] == 48 << 20
                    assert record["chunk_sizing"]["dseq_kib"] > 0
                    if saved:
                        assert data == saved
                    saved = data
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
