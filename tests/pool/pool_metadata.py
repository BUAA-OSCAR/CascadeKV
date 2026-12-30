# SPDX-License-Identifier: Apache-2.0
"""Exercise the production 1 GiB boundary using tiny, synthetic 4 KiB blocks."""

import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile

from pool_transfer import run


STORE_GIB = 37
FREE = STORE_GIB - 2  # SPDK reservation and super blob


def corrupt_ranges(root, tool, store):
    # Give both mirrors valid CRCs but invalid geometry. The checker must
    # reject these before reading a descriptor or reclaiming any blob.
    def checksum(data):
        crc = 0xFFFFFFFF
        for b in data:
            crc ^= b
            for _ in range(8):
                crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
        return crc ^ 0xFFFFFFFF

    with (root / "meta.img").open("r+b", buffering=0) as f:

        def read(off, n):
            f.seek(off)
            return f.read(n)

        base = next(
            i for i in range(1 << 20, STORE_GIB << 30, 1 << 30) if read(i, 8) == b"CCKVDIR3"
        )
        offsets = [base, base + (1 << 20)]
        original = read(base, 8192)
        assert read(offsets[1], 8192) == original
        assert struct.unpack_from("<I", original, 32)[0] == 3
        assert struct.unpack_from("<I", original, 48)[0] == 1
        try:
            # Both mirrors describe an empty catalog with a valid short-header
            # CRC. Reject it before interpreting any metadata as a blob ID.
            header = bytearray(4096)
            header[:32] = original[:32]
            header[:8] = b"CCKVDIR2"
            struct.pack_into("<I", header, 44, 2)
            struct.pack_into("<I", header, 40, checksum(header[:48]))
            for pos in offsets:
                f.seek(pos)
                f.write(header)
            for action in ("list", "check"):
                run(tool, action, "--config", store, failure="both directory copies invalid")
                assert all(read(pos, 8192) == header + original[4096:] for pos in offsets)
            for off, value, error in (
                (224 + 16, 2 << 20, "overlapping metadata"),
                (224 + 16, (1 << 64) - (1 << 17), "invalid metadata range"),
                (224 + 216, 1 << 17, "wrong metadata reservation"),
                (3 * 224, (1 << 64) - 1, "inconsistent metadata extension"),
            ):
                data = bytearray(original)
                struct.pack_into("<Q", data, 4096 + off, value)
                struct.pack_into("<II", data, 36, checksum(data[4096:]), 0)
                struct.pack_into("<I", data, 40, checksum(data[:56]))
                for pos in offsets:
                    f.seek(pos)
                    f.write(data)
                run(tool, "check", "--config", store, failure=error)
        finally:
            for pos in offsets:
                f.seek(pos)
                f.write(original)
    print("PASS CRC-valid overlap, overflow, invalid length and missing extension")


def test(root, uring, spdk):
    os.environ["CKV_TEST_IMAGE"] = str(root / "meta.img")
    tool = root / "ckv-pool"
    shutil.copy(spdk / "ckv-pool", tool)
    (root / "ckv-pool-spdk").symlink_to(spdk / "pool_spdk_test")
    (root / "ckv-pool-io_uring").symlink_to(uring / "ckv-pool-io_uring")
    cpus = sorted(os.sched_getaffinity(0))
    model = root / "model.json"
    model.write_text(
        json.dumps(
            dict(
                num_hidden_layers=1,
                num_attention_heads=1,
                num_key_value_heads=1,
                head_dim=4,
            )
        )
    )
    device = dict(
        backend="spdk",
        store_gib=STORE_GIB,
        offset_mib=1,
        snapshot_core=cpus[1],
        allow_raw_nvme=True,
        shm_id=111,
        devices=["0000:00:00.0"],
    )
    store = root / "store.json"
    store.write_text(json.dumps(device))

    def profile(name, count, raw=True):
        p = root / (name + ".json")
        d = dict(
            cores=cpus[:1],
            ranks=1,
            snapshot_core=cpus[1],
            capacity=count,
            model_config=str(model),
            read_priority=False,
        )
        if raw:
            d.update(device, pool_name=name)
        else:
            d.update(backend="io_uring", storage_path=str(root / name))
        p.write_text(json.dumps(d))
        return p

    def create(p, **kw):
        run(tool, "create", "--config", p, **kw)

    def delete(p):
        run(tool, "delete", "--config", p, "--confirm-name", p.stem)

    def report(blobs, free):
        s = run(tool, "list", "--config", store)
        assert f"metadata_blobs={blobs} " in s and f"free_gib={free} orphans=0" in s, s
        return {
            name: (int(off), int(n))
            for name, off, n in re.findall(
                r"^pool=(\S+) .* metadata_offset=(\d+) metadata_bytes=(\d+)", s, re.M
            )
        }

    run(tool, "mkfs", "--config", store, "--init-device")
    report(1, FREE)
    # 15 data clusters. Even one pool needs more than an entire metadata blob.
    big = profile("big", 3728241)
    create(big)
    assert report(2, FREE - 16)["big"] == (2 << 20, 1025 << 20)
    run(tool, "check", "--config", big)
    create(profile("overflow", (FREE - 15) * 262144), failure="not enough space")
    report(2, FREE - 16)
    delete(big)
    report(1, FREE)
    print("PASS >1 GiB metadata, insufficient-space preflight and tail release")

    # Leave 1 MiB + 128 KiB in the root. The next descriptor fits, but its
    # first snapshot bank crosses the boundary after 120 KiB of records.
    pad = profile("pad", 3713223)
    cross = profile("cross", 2048)
    peer = profile("peer", 2048)
    source = profile("source", 2048, False)
    run(uring / "pool_pattern", source, "1", "1024", "same")
    create(pad)
    # Publish a new extension with a nonempty directory. Losing either side
    # of the first commit must preserve the older pool, never a dangling map.
    for point in ("before", "after"):
        os.environ["CKV_TEST_CRASH_DIRECTORY"] = point
        try:
            create(cross, failure=f"crashed {point} directory commit")
        finally:
            del os.environ["CKV_TEST_CRASH_DIRECTORY"]
        state = run(tool, "list", "--config", store)
        assert "pool=pad " in state and ("pool=cross " in state) == (point == "after")
        sid = re.search(r"store=([a-f0-9]+)", state)[1]
        fix = [tool, "check", "--config", store, "--confirm-store", sid]
        create(peer, failure="repair directory")
        run(*fix, "--repair")
        if point == "before":
            assert "orphans=2" in state, state
            run(*fix, "--reclaim-orphans", "2")
            report(1, FREE - 15)
        else:
            report(2, FREE - 17)
    print("PASS interrupted extension publication and orphan cleanup")
    create(peer)
    before = report(2, FREE - 18)
    corrupt_ranges(root, tool, store)
    assert before["cross"][0] == (1 << 30) - (1 << 20) - (128 << 10)
    for dest in (cross, peer):
        run(tool, "copy", "--src", source, "--dst", dest)
        run(tool, "verify", "--src", source, "--dst", dest)
    delete(cross)
    assert report(2, FREE - 17)["peer"] == before["peer"]
    create(cross)
    assert report(2, FREE - 18) == before
    assert "committed=0" in run(tool, "check", "--config", cross)
    run(tool, "verify", "--src", source, "--dst", peer)
    delete(peer)
    report(2, FREE - 17)
    delete(cross)
    report(1, FREE - 15)
    delete(pad)
    report(1, FREE)
    print(
        "PASS cross-blob snapshot I/O, reuse, peer isolation and extension reclamation"
    )

    # Leave a hole between two live regions. The final pool's snapshots
    # must remain at the same offset, even when the hole gets a new Blob ID.
    lead = profile("lead", 3717319)  # 1022 MiB after the two mirrors
    middle = profile("middle", 3724600)  # exactly 1 GiB
    for p in (lead, middle, peer):
        create(p)
    run(tool, "copy", "--src", source, "--dst", peer)
    positions = report(3, FREE - 33)
    assert positions["peer"][0] == 2 << 30
    delete(middle)
    assert report(2, FREE - 17)["peer"] == positions["peer"]
    create(middle)
    assert report(3, FREE - 33) == positions
    run(tool, "verify", "--src", source, "--dst", peer)
    print("PASS non-tail extension release and reuse without moving live snapshots")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="ckv-meta-space-") as tmp:
        test(Path(tmp), *[Path(p).resolve() for p in sys.argv[1:]])
