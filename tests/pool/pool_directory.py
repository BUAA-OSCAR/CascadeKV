# SPDX-License-Identifier: Apache-2.0
"""A real SPDK Blobstore on a private sparse file. No PCI, GPUs or hugepages."""

from pathlib import Path
import json
import os
import re
import shutil
import sys
import tempfile

from pool_transfer import run
from pool_recovery import reject_invalid_tags, retry_publication


def test(root, uring, spdk):
    image = root / "store.img"
    os.environ["CKV_TEST_IMAGE"] = str(image)
    tool = root / "ckv-pool"
    for name in ("ckv-pool", "ckv-fsck", "ckv-mkfs"):
        shutil.copy(spdk / name, root)
    (root / "ckv-pool-spdk").symlink_to(spdk / "pool_spdk_test")
    (root / "ckv-pool-io_uring").symlink_to(uring / "ckv-pool-io_uring")
    cpus = sorted(os.sched_getaffinity(0))

    def profile(name, mla=True, raw=False, tp=1, capacity=None):
        p = root / (name + ".json")
        model = root / ("mla-model.json" if mla else "qwen-model.json")
        model.write_text(
            json.dumps(
                dict(num_hidden_layers=27, kv_lora_rank=512, qk_rope_head_dim=64)
                if mla
                else dict(
                    num_hidden_layers=48,
                    num_attention_heads=40,
                    num_key_value_heads=8,
                    head_dim=128,
                )
            )
        )
        cfg = dict(
            cores=cpus[:tp],
            snapshot_core=cpus[tp],
            ranks=tp,
            model_config=str(model),
            capacity=capacity or (170 if mla else 6),
            read_priority=False,
        )
        if raw:
            cfg.update(
                backend="spdk",
                store_gib=12,
                pool_name=name,
                offset_mib=1,
                allow_raw_nvme=True,
                shm_id=111,
                devices=["0000:00:00.0"],
            )
        else:
            cfg.update(backend="io_uring", storage_path=str(root / name))
        p.write_text(json.dumps(cfg))
        return p

    def seed(p, first, n, fingerprint="same"):
        run(uring / "pool_pattern", p, str(first), str(n), fingerprint)

    def copy(a, b, *opts, **kwargs):
        return run(tool, "copy", "--src", a, "--dst", b, *opts, **kwargs)

    def verify(a, b, *opts):
        return run(tool, "verify", "--src", a, "--dst", b, *opts)

    ds, qw = profile("deepseek", raw=True, tp=2), profile("qwen", False, True)
    store = root / "store.json"
    store.write_text(
        json.dumps(
            {
                k: v
                for k, v in json.loads(ds.read_text()).items()
                if k
                in (
                    "backend",
                    "store_gib",
                    "devices",
                    "offset_mib",
                    "snapshot_core",
                    "shm_id",
                    "allow_raw_nvme",
                )
            }
        )
    )
    # Use an isolated image for automatic sizing, then reopen it on a
    # larger simulated device. No open operation may grow the existing store.
    auto = root / "auto.json"
    settings = json.loads(store.read_text())
    del settings["store_gib"]
    auto.write_text(json.dumps(settings))
    scratch = root / "auto.img"
    os.environ["CKV_TEST_IMAGE"] = str(scratch)
    os.environ["CKV_TEST_MEMBER_MIB"] = str(5 * 1024 + 2)
    mkfs = root / "ckv-mkfs"
    run(mkfs, "--config", auto, "--protect", store, "--dry-run",
        failure="range overlaps protected store")
    run(mkfs, "--config", store, "--protect", auto, "--dry-run",
        failure="range overlaps protected store")
    run(mkfs, "--config", auto, "--init-device")
    assert scratch.stat().st_size == (5 << 30) + (2 << 20)
    os.environ["CKV_TEST_MEMBER_MIB"] = str(10 * 1024 + 1)
    assert "store_gib=5" in run(tool, "list", "--config", auto)
    run(tool, "check", "--config", auto)
    assert scratch.stat().st_size == (5 << 30) + (2 << 20)
    os.environ["CKV_TEST_IMAGE"] = str(image)
    run(root / "ckv-mkfs", "--config", store, "--init-device")
    os.environ["CKV_TEST_MEMBER_MIB"] = str(16 * 1024 + 1)
    assert "store_gib=12" in run(tool, "list", "--config", auto)
    print("PASS auto format, fixed store discovery and no implicit growth")
    assert "pools=0" in run(tool, "list", "--config", store)
    fsck, mkfs = root / "ckv-fsck", root / "ckv-mkfs"
    run(
        mkfs,
        "--config",
        store,
        "--protect",
        store,
        "--dry-run",
        failure="range overlaps protected store",
    )
    run(mkfs, "--config", store, "--dry-run", failure="existing SPDK")
    run(mkfs, "--config", store, failure="existing SPDK")
    run(mkfs, "--config", store, "--protect", store, "-f", "--confirm-store", "0" * 32, failure="overlaps protected")
    test_format(root, mkfs, store, image)
    run(fsck, "--config", store, "--repair", failure="--confirm-store")
    run(
        fsck,
        "--config",
        store,
        "--repair",
        "--confirm-store",
        "bad",
        failure="UUID does not match",
    )
    run(fsck, "--config", store)
    print("PASS format safety, read-only audit and store confirmation")
    for p in (ds, qw):
        run(tool, "create", "--config", p)
    run(tool, "create", "--config", ds, failure="already exists")
    out = run(tool, "list", "--config", ds)
    assert "blobs=2" in out and "pools=2" in out and "orphans=0" in out, out
    assert "directory_version=3 metadata_blobs=1 " in out, out
    assert "free_gib=7 " in out, out  # 12 - SPDK - root - 3 data blobs
    assert re.search(r"^pool=deepseek .* metadata_offset=2097152 ", out, re.M), out
    print(out.strip())

    a, b, c = profile("first"), profile("second"), profile("back")
    stride = 7776 * 1024
    seed(a, 0, 136)
    assert (root / "first/data/blob_000000.dat").stat().st_size == 135 * stride
    assert "missing=136" in copy(a, ds, "--dry-run")
    copy(a, ds)
    verify(a, ds)
    automatic = root / "auto-model.json"
    cfg = json.loads(ds.read_text())
    del cfg["store_gib"]
    automatic.write_text(json.dumps(cfg))
    verify(a, automatic)
    assert "committed=136" in run(tool, "check", "--config", automatic)

    # Inspect cluster starts directly, without the C++ address map. A
    # symmetric bug in the reader and writer could pass a round trip.
    def prefix(key):
        return bytes((key * 23 + j) % 251 for j in range(64))

    with image.open("rb") as f:
        starts = {}
        for offset in range(1 << 20, 12 << 30, 1 << 30):
            f.seek(offset)
            starts[f.read(64)] = offset
        first, second = starts[prefix(0)], starts[prefix(134)]
        assert first != second
        for key, offset in (
            (133, first + 133 * stride),
            (134, second),
            (135, second + stride),
        ):
            f.seek(offset)
            assert f.read(64) == prefix(key)
    print("PASS independent raw cluster offsets for blocks 134/135/136")
    copy(ds, c)
    verify(a, c)
    # Directly check both sides of each container transition.
    for i in (133, 134, 135):
        file = root / ("back/data/blob_%06d.dat" % (i // 135))
        with file.open("rb") as f:
            f.seek(i % 135 * stride)
            assert f.read(1)[0] == (i * 23) % 251
    print("PASS MLA 136 blocks, 135/file vs 134/blob, both directions")

    seed(b, 134, 4)
    run(tool, "check", "--config", ds)
    result = copy(b, ds, "--merge", "--dry-run")
    assert "duplicate_keys=2 missing=2" in result, result
    assert "committed=136" in run(tool, "info", "--config", ds)
    os.environ["CKV_TEST_IO_ERROR"] = "1"
    try:
        copy(b, ds, "--merge", failure="injected transfer failure")
    finally:
        del os.environ["CKV_TEST_IO_ERROR"]
    verify(a, ds)
    copy(b, ds, "--merge")
    assert "missing=0" in copy(b, ds, "--merge")
    verify(b, ds, "--subset")
    assert "committed=138" in run(root / "ckv-fsck", "--config", ds)
    copy(ds, c, "--merge")
    verify(ds, c, "--subset")
    with (root / "second/data/blob_000000.dat").open("r+b") as f:
        f.write(b"BAD")
    copy(b, ds, "--merge", failure="payload mismatch")
    run(tool, "check", "--config", ds)
    print("PASS merge, no-op, interrupted merge, conflict, subset verification")

    q1, q2 = profile("q1", False), profile("q2", False, tp=2)
    seed(q1, 30, 2)
    seed(q2, 31, 2)
    reject_invalid_tags(root / "q2", q2, uring / "pool_pattern", tool)
    retry_publication(root, q1, qw, profile("retry", False), tool, copy, verify)
    assert "duplicate_keys=1 missing=1" in copy(q2, qw, "--merge")
    verify(q1, qw, "--subset")
    verify(q2, qw, "--subset")
    full = profile("full", False, capacity=4)
    seed(full, 50, 4)
    copy(full, qw, "--merge", failure="insufficient destination capacity")
    assert "committed=3" in run(tool, "check", "--config", qw)
    wrong = profile("wrong", False)
    seed(wrong, 31, 1, "other")
    copy(wrong, qw, "--merge", failure="fingerprint differs")
    run(
        tool,
        "delete",
        "--config",
        qw,
        "--confirm-name",
        "deepseek",
        failure="must match",
    )
    run(tool, "delete", "--config", qw, "--confirm-name", "qwen")
    assert "pools=1" in run(tool, "list", "--config", ds)
    verify(ds, c, "--subset")
    run(tool, "create", "--config", qw)
    assert "committed=0" in run(tool, "check", "--config", qw)
    print("PASS cross-writer TP 1/2, fingerprint, deletion, isolation and reuse")

    # Two independent sparse stores avoid contaminating the healthy store.
    # Deletion must keep data reachable before commit and must not reclaim
    # anything while an older copy of the directory could still refer to it.
    for point, expected in (("before", 1), ("after", 0)):
        os.environ["CKV_TEST_IMAGE"] = str(root / (point + ".img"))
        run(tool, "mkfs", "--config", store, "--init-device")
        run(tool, "create", "--config", qw)
        copy(q1, qw)
        os.environ["CKV_TEST_CRASH_DIRECTORY"] = point
        try:
            run(
                tool,
                "delete",
                "--config",
                qw,
                "--confirm-name",
                "qwen",
                failure=f"crashed {point} directory commit",
            )
        finally:
            del os.environ["CKV_TEST_CRASH_DIRECTORY"]
        report = run(tool, "list", "--config", store)
        assert f"pools={expected}" in report, report
        if expected:
            verify(q1, qw)
        else:
            assert "orphans=1" in report, report
        sid = re.search(r"store=([a-f0-9]+)", report)[1]
        fix = [fsck, "--config", store, "--confirm-store", sid]
        if expected:
            # Deleting the last entry writes no payload before the commit.
            run(fsck, "--config", store)
        else:
            run(fsck, "--config", store, failure="needs attention")
            run(*fix, "--reclaim-orphans", "1", failure="repair both")
        run(*fix, "--repair")
        if not expected:
            run(*fix, "--reclaim-orphans", "2", failure="count changed")
            assert "reclaimed=1" in run(*fix, "--reclaim-orphans", "1")
        else:
            verify(q1, qw)
        run(fsck, "--config", store)
        assert "orphans=0" in run(tool, "list", "--config", store)
        assert "healthy" in run(*fix, "--repair")
        print("PASS directory repair and guarded reclamation", point)
    os.environ["CKV_TEST_IMAGE"] = str(image)
    print("PASS process death before and after directory commit")

    # Both catalog headers are in the same one-cluster super blob.
    with image.open("r+b", buffering=0) as f:

        def signature(pos):
            f.seek(pos)
            return f.read(8) == b"CCKVDIR3"

        base = next(pos for pos in range(1 << 20, 12 << 30, 1 << 30) if signature(pos))
        assert signature(base + (1 << 20))
        f.seek(base)
        f.write(bytes(4096))
        assert "pools=2" in run(tool, "list", "--config", ds)
        run(tool, "check", "--config", ds, failure="needs attention")
        sid = re.search(r"store=([a-f0-9]+)", run(tool, "list", "--config", ds))[1]
        run(fsck, "--config", store, "--repair", "--confirm-store", sid)
        run(fsck, "--config", ds)
        verify(ds, c, "--subset")
        assert signature(base)
        f.seek(base)
        f.write(bytes(4096))
        f.seek(base + (1 << 20))
        f.write(bytes(4096))
        run(tool, "list", "--config", ds, failure="both directory copies invalid")
        run(
            fsck,
            "--config",
            store,
            "--repair",
            "--confirm-store",
            sid,
            failure="both directory copies invalid",
        )
    print("PASS directory recovery and refusal when both copies are invalid")


def test_format(root, mkfs, store, image):
    config = json.loads(store.read_text())
    uid = run(root / "ckv-pool", "list", "--config", store).split("store=")[1].split()[0]
    replace = ["--force", "--confirm-store", uid]
    run(mkfs, "--config", store, "--force", failure="--confirm-store")
    run(mkfs, "--config", store, "-f", "--confirm-store", "0" * 32,
        failure="UUID does not match")
    origin = 1 << 20
    with image.open("r+b", buffering=0) as f:
        f.seek(origin)
        header = f.read(4096)
        f.seek(-(1 << 20) - 1, 2)
        f.write(b"X")
        run(mkfs, "--config", store, "--dry-run", *replace, "--discard")
        f.seek(origin)
        assert f.read(4096) == header
        f.seek(-(1 << 20) - 1, 2)
        assert f.read(1) == b"X"
        for pos, msg in [(4095, "unverifiable"), (0, "damaged")]:
            f.seek(origin + pos)
            f.write(bytes([header[pos] ^ 1]))
            run(mkfs, "--config", store, *replace, failure=msg)
            run(mkfs, "--config", store, failure="existing SPDK")
            f.seek(origin)
            f.write(header)
    run(mkfs, "--config", store, *replace, "--discard")
    with image.open("rb") as f:
        f.seek(-(1 << 20) - 1, 2)
        assert f.read(1) == b"\x00"
    # Foreign signatures are never overridden, even with --force.
    foreign = root / "foreign.img"
    os.environ["CKV_TEST_IMAGE"] = str(foreign)
    try:
        for offset, magic in [(0, b"XFSB"), (1080, b"\x53\xef"), (4096, b"EFI PART"),
                              (4096, b"\xfc\x4e\x2b\xa9"), (510, b"\x55\xaa")]:
            with foreign.open("wb") as f:
                f.truncate((config["store_gib"] << 30) + origin + (1 << 20))
                f.seek(origin + offset)
                f.write(magic)
            run(mkfs, "--config", store, *replace, "--discard", failure="refusing mkfs")
            with foreign.open("rb") as f:
                f.seek(origin + offset)
                assert f.read(len(magic)) == magic
    finally:
        os.environ["CKV_TEST_IMAGE"] = str(image)
    print("PASS bounded mkfs, force, protection, read-only preview and discard")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="ckv-directory-") as tmp:
        test(Path(tmp), *[Path(p).resolve() for p in sys.argv[1:]])
