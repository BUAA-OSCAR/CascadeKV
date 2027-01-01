# SPDX-License-Identifier: Apache-2.0
"""Use a new file pool for both the write and post-restart read phases."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def run(meta, worker, mode="fallback"):
    cores = sorted(os.sched_getaffinity(0))
    staged = mode in ("staged1", "staged2")
    tp = 2 if mode == "staged2" else 1
    required = 3 if mode == "split" else tp + 1
    if len(cores) < required:
        raise RuntimeError(f"{required} CPU IDs are required")
    with tempfile.TemporaryDirectory(prefix="ckv-pool-") as root:
        root = Path(root)
        config = root / "io.json"
        model = root / "config.json"
        shape = (
            dict(num_hidden_layers=27, kv_lora_rank=512, qk_rope_head_dim=64)
            if staged
            else dict(
                num_hidden_layers=48,
                num_attention_heads=40,
                num_key_value_heads=8,
                head_dim=128,
            )
        )
        model.write_text(json.dumps(shape))
        io = dict(
            backend="io_uring",
            storage_path=str(root / "files"),
            model_config=str(model),
            capacity=4,
            ranks=tp,
            cores=cores[:tp],
            snapshot_core=cores[tp],
            read_priority=True,
            read_qd=32,
            snapshot_interval_ms=5000,
        )
        phases = (mode,) if staged else ("init", "write", "recover", "evict", "verify")
        if mode == "split":
            phases = ("seed", "async", "split")
        if staged:
            io["staging_gib"] = 1
        config.write_text(json.dumps(io))
        calibration = root / "calibration.json"
        measurements = dict(ssd_gib_s=8, h2d_gib_s=16, control_us=0.25,
                            dseq_kib=128, ssd_count=2, stripe_kib=128)
        if mode == "calibrated":
            calibration.write_text(json.dumps(measurements))
        elif mode == "offline":
            tool = Path(meta).with_name("ckv-calibrate")
            data = subprocess.check_output([tool, config], timeout=60)
            record = json.loads(data)
            assert set(record) == set(measurements) | {"dseq_max_kib"}
            assert record["ssd_count"] == 1 and record["stripe_kib"] == 32
            assert 32 <= record["dseq_kib"] <= record["dseq_max_kib"]
            calibration.write_bytes(data)
        elif not staged and mode not in ("fallback", "retune", "split"):
            raise ValueError(mode)
        for phase in phases:
            if mode == "split" and phase != "seed":
                io.update(ranks=2, cores=cores[:2], snapshot_core=cores[2])
                config.write_text(json.dumps(io))
            # Reopen the same snapshots under different runtime limits.
            if phase in ("recover", "verify"):
                if mode in ("calibrated", "retune"):
                    measurements["control_us"] = 1 if mode == "calibrated" and phase == "recover" else 0.25
                    calibration.write_text(json.dumps(measurements))
                # Cross-layer restores must ignore the MLA stream setting.
                io["mla_restore_high_priority"] = phase == "recover"
                config.write_text(json.dumps(io))
            sock = root / f"{phase}.sock"
            # Startup never needs a visible GPU, even on a brand new pool.
            saved = calibration.read_bytes() if calibration.exists() else None
            before = config.read_bytes()
            proc = subprocess.Popen([meta, config, sock], env=dict(os.environ, CUDA_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES=""))
            try:
                for _ in range(500):
                    if sock.exists() or proc.poll() is not None:
                        break
                    time.sleep(.01)
                if not sock.exists():
                    raise RuntimeError("metadata did not start")
                assert config.read_bytes() == before
                assert not list((root / "files").glob("calibration*.json"))
                assert (calibration.read_bytes() if calibration.exists() else None) == saved
                if phase != "init":
                    cmd = [worker, config, sock, phase]
                    if mode == "offline":
                        cmd.append("--fork")
                    subprocess.run(cmd, check=True, timeout=22)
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
