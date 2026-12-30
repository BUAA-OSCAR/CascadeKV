# SPDX-License-Identifier: Apache-2.0
"""Cross-build tests. Use a real Blobstore backed by private files, never PCI."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile
import time


def run(*args, failure=None, timeout=60):
    p = sp.run(args, stdout=sp.PIPE, stderr=sp.STDOUT, timeout=timeout, text=True)
    if (failure is None and p.returncode) or (
        failure is not None and (not p.returncode or failure not in p.stdout)
    ):
        raise RuntimeError(f"{args}: exit {p.returncode}\n{p.stdout}")
    return p.stdout


def worker(build, root, profile, phase, binary):
    sock = root / "meta.sock"
    with sp.Popen([build / "ckv-meta", profile, sock]) as meta:
        try:
            for _ in range(400):
                if meta.poll() is not None:
                    raise RuntimeError("ckv-meta failed")
                if sock.is_socket():
                    break
                time.sleep(0.05)
            else:
                raise TimeoutError("ckv-meta not ready")
            print(run(binary, profile, sock, phase).strip())
        finally:
            if meta.poll() is None:
                meta.terminate()
            if meta.wait(timeout=30):
                raise RuntimeError("metadata shutdown failed")


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
    return h.digest()


def test(root, build, model, mla, binary):
    def profile(name, tp, capacity, backend="io_uring"):
        path = root / (name + ".json")
        cores = sorted(os.sched_getaffinity(0))
        cfg = dict(
            backend=backend,
            ranks=tp,
            capacity=capacity,
            cores=cores[:tp],
            snapshot_core=cores[tp],
            model_config=str(model),
            read_priority=False,
            snapshot_interval_ms=100,
        )
        if backend == "io_uring":
            cfg.update(storage_path=str(root / name))
        else:
            cfg.update(
                devices=["0000:00:00.0"], shm_id=111, offset_mib=1, allow_raw_nvme=True
            )
        path.write_text(json.dumps(cfg))
        return path

    image = root / "media.bin"
    os.environ["CKV_TEST_IMAGE"] = str(image)
    tool = root.parent / "ckv-pool"
    src = profile("original", 1, 4)
    raw = profile("spdk", 2, 5, "spdk")
    dst = profile("restored", 1, 4)
    if mla:
        run(build / "pool_fixture", "write", src)
    else:
        worker(build, root, src, "write", binary)
    files = [p for p in (root / "original").rglob("*") if p.is_file()]
    before = {p: digest(p) for p in files}
    # Offline opens must also reject a path-based marker at its original path.
    layout = root / "original" / "layout"
    marker = layout.read_text()
    legacy = marker.rsplit("/uuid:", 1)[0] + "/" + str(layout.parent)
    layout.write_text(legacy)
    run(tool, "info", "--config", src, failure="path-based pools are unsupported")
    assert layout.read_text() == legacy
    layout.write_text(marker)
    print(run(tool, "info", "--config", src).strip())
    lock = os.open(root / "original", os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(tool, "info", "--config", src, failure="pool already open")
    finally:
        os.close(lock)
    bad = profile("other", 1, 4)
    other = root / "other_model.json"
    other.write_text(
        json.dumps(
            dict(
                num_hidden_layers=48,
                num_attention_heads=40,
                num_key_value_heads=8,
                head_dim=128,
            )
            if mla
            else dict(num_hidden_layers=27, kv_lora_rank=512, qk_rope_head_dim=64)
        )
    )
    bad.write_text(
        json.dumps(dict(json.loads(bad.read_text()), model_config=str(other)))
    )
    run(tool, "copy", "--src", src, "--dst", bad, failure="incompatible KV layouts")
    assert not (root / "other").exists()
    # A dry-run now opens the destination read-only after explicit creation.
    assert not image.exists()
    for op in ("create", "info", "check"):
        run(tool, op, "--config", raw, failure="pool_name")
    run(tool, "create", "--config", raw, "--create-blobstore", failure="unrecognized")
    run(tool, "copy", "--src", src, "--dst", raw, failure="pool_name")
    run(root.parent / "ckv-pool-spdk", "info", raw, failure="pool_name")
    assert not image.exists()
    raw.write_text(json.dumps(dict(json.loads(raw.read_text()), pool_name="test", store_gib=4)))
    # A full zero scan is optional. Fast initialization leaves tail data alone.
    dirty = root / "nonzero.bin"
    os.environ["CKV_TEST_IMAGE"] = str(dirty)
    os.environ["CKV_TEST_NONZERO_TAIL"] = "1"
    try:
        run(tool, "mkfs", "--config", raw, "--init-device", "--check-zero",
            failure="unregistered nonzero")
        run(tool, "mkfs", "--config", raw, "--init-device")
    finally:
        del os.environ["CKV_TEST_NONZERO_TAIL"]
        os.environ["CKV_TEST_IMAGE"] = str(image)
    with dirty.open("rb") as media:
        media.seek(1 << 20)
        assert media.read(8) == b"SPDKBLOB"
        media.seek(-(1 << 20) - 1, os.SEEK_END)
        assert media.read(1) == b"X"

    run(tool, "mkfs", "--config", raw, "--init-device")
    run(tool, "create", "--config", raw)
    run(tool, "copy", "--src", src, "--dst", raw, "--dry-run")
    # Fail a payload write after the import marker is durable.
    os.environ["CKV_TEST_IO_ERROR"] = "1"
    try:
        run(
            tool,
            "copy",
            "--src",
            src,
            "--dst",
            raw,
            failure="injected transfer failure",
        )
    finally:
        del os.environ["CKV_TEST_IO_ERROR"]
    run(tool, "info", "--config", raw, failure="invalid SPDK snapshot headers")
    print(run(tool, "copy", "--src", src, "--dst", raw).strip())
    assert before == {p: digest(p) for p in files}
    run(tool, "copy", "--src", src, "--dst", raw, failure="fresh, unused")
    saved = digest(image)
    run(tool, "verify", "--src", src, "--dst", raw)
    run(tool, "create", "--config", dst)
    run(tool, "create", "--config", dst, failure="refusing to replace")
    # Simulate a stopped import before the first valid snapshot was published.
    with (root / "restored/metadata/snapshot_A.dat").open("r+b") as f:
        f.write(b"CascadeKV offline import v1".ljust(4096, b"\0"))
    run(tool, "info", "--config", dst, failure="no valid A/B snapshot")
    run(tool, "copy", "--src", raw, "--dst", dst)
    run(tool, "verify", "--src", raw, "--dst", dst)
    assert saved == digest(image)
    run(tool, "verify", "--src", src, "--dst", dst)
    run(tool, "copy", "--src", raw, "--dst", dst, failure="fresh, unused")
    run(
        tool,
        "copy",
        "--src",
        raw,
        "--dst",
        profile("tiny", 1, 1),
        failure="insufficient destination capacity",
    )
    assert not (root / "tiny").exists()
    if mla:
        run(build / "pool_fixture", "read", dst)
    else:
        worker(build, root, dst, "recover", binary)
    with (root / "restored/data/blob_000000.dat").open("r+b") as f:
        old = f.read(1)
        f.seek(0)
        f.write(bytes([old[0] ^ 1]))
    run(tool, "verify", "--src", raw, "--dst", dst, failure="payload mismatch")
    print("PASS", model.parent.name, "file -> Blobstore -> file")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uring", type=Path)
    parser.add_argument("spdk", type=Path)
    parser.add_argument("--worker", type=Path, help="Worker executable (default: host mock)")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="ckv-transfer-") as tmp:
        root = Path(tmp).resolve()
        build = args.uring.resolve()
        shutil.copy(build / "ckv-pool", root)
        (root / "ckv-pool-io_uring").symlink_to(build / "ckv-pool-io_uring")
        (root / "ckv-pool-spdk").symlink_to(args.spdk.resolve() / "pool_spdk_test")
        for name, dims in [
            (
                "page",
                dict(
                    num_hidden_layers=48,
                    num_attention_heads=40,
                    num_key_value_heads=8,
                    head_dim=128,
                ),
            ),
            ("mla", dict(num_hidden_layers=27, kv_lora_rank=512, qk_rope_head_dim=64)),
        ]:
            sub = root / name
            sub.mkdir()
            model = sub / "config.json"
            model.write_text(json.dumps(dims))
            test(sub, build, model, name == "mla", args.worker or build / "uring_worker_test")


if __name__ == "__main__":
    main()
