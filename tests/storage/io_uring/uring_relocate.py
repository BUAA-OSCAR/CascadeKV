# SPDX-License-Identifier: Apache-2.0
"""Write locally, copy a stopped pool and verify recovery with a fresh worker."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import uuid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta")
    parser.add_argument("worker")
    parser.add_argument("--destination", type=Path, help="Existing scratch parent, e.g. NFS")
    parser.add_argument("--auto", action="store_true", help="Probe the destination using CUDA")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="ckv-src-") as local, \
            tempfile.TemporaryDirectory(prefix="ckv-dst-", dir=args.destination) as target:
        root = Path(local)
        source = root / "original"
        copy = Path(target) / "copy"
        other = Path(target) / "other"
        model = root / "config.json"
        model.write_text(json.dumps(dict(num_hidden_layers=48, num_attention_heads=40,
                                         num_key_value_heads=8, head_dim=128)))
        cores = sorted(os.sched_getaffinity(0))
        if len(cores) < 2:
            raise RuntimeError("two CPU IDs are required")
        core, snapshot = cores[:2]
        config = root / "io.json"
        options = dict(backend="io_uring", ranks=1, cores=[core], snapshot_core=snapshot,
                       read_priority=True, capacity=4, model_config=str(model),
                       auto_calibrate=False, snapshot_interval_ms=100)
        target_options = dict(options, auto_calibrate=args.auto)

        def run(pool, settings, phase=None, *, reject=False, mismatch=False):
            sock = root / (uuid.uuid4().hex + ".sock")
            config.write_text(json.dumps(dict(settings, storage_path=str(pool))))
            proc = subprocess.Popen([args.meta, config, sock])
            try:
                if reject:
                    assert proc.wait(timeout=10) != 0, "bad profile accepted"
                    return
                for _ in range(6000):
                    if sock.exists() or proc.poll() is not None:
                        break
                    time.sleep(.01)
                assert sock.exists(), "metadata failed to start"
                if phase == "write":
                    second = subprocess.run([args.meta, config, root / "other.sock"],
                                            stderr=subprocess.PIPE, timeout=10)
                    assert second.returncode and b"pool already open" in second.stderr, second.stderr
                if phase:
                    worker = subprocess.run([args.worker, config, sock, phase], timeout=30,
                                            stderr=subprocess.PIPE if mismatch else None)
                    if mismatch:
                        assert worker.returncode != 0, "foreign snapshot accepted"
                        assert b"mismatched model or io_uring storage geometry" in worker.stderr, worker.stderr
                    else:
                        worker.check_returncode()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                try:
                    code = proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise
                if not reject and not mismatch:
                    assert code == 0, code

        run(source, options, "write")
        marker = (source / "layout").read_text()
        assert uuid.UUID(marker.split("/uuid:")[1]).version == 4 and local not in marker
        # File permissions alone must not bypass structural checks.
        alias = root / "layout-link"
        os.link(source / "layout", alias)
        run(source, options, reject=True)
        alias.unlink()
        (source / "layout").rename(alias)
        (source / "layout").symlink_to(alias)
        run(source, options, reject=True)
        (source / "layout").unlink()
        alias.rename(source / "layout")
        shutil.copytree(source, copy)
        source.rename(root / "offline")
        run(copy, target_options, "recover")
        records = {f.name: f.read_bytes() for f in copy.glob("calibration-*.json")}
        if args.auto:
            assert len(records) == 1
            sizing = json.loads(next(iter(records.values())))["chunk_sizing"]
            assert sizing["ssd_count"] == 1 and sizing["stripe_kib"] == 32
            assert 32 <= sizing["dseq_kib"] <= sizing["dseq_max_kib"]
        run(copy, target_options, "recover")
        assert records == {f.name: f.read_bytes() for f in copy.glob("calibration-*.json")}
        direct = dict(target_options, auto_calibrate=False)
        run(other, direct, "write")
        run(other, direct, "recover")
        returned = root / "returned"
        shutil.copytree(other, returned)
        run(returned, options, "recover")
        other_marker = (other / "layout").read_text()
        assert other_marker != marker
        (copy / "layout").write_text(other_marker)
        run(copy, target_options, "recover", mismatch=True)
        (copy / "layout").write_text(marker[:-1] + "!")
        run(copy, target_options, reject=True)
        (copy / "layout").write_text(marker)
        run(copy, target_options, "recover")
        print("PASS relocation, UUID isolation, marker validation and restart")


if __name__ == "__main__":
    main()
