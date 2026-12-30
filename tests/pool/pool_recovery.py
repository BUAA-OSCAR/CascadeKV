# SPDX-License-Identifier: Apache-2.0
"""Exercise snapshot validation and interrupted publication in private test pools."""

import os
import struct
import zlib

from pool_transfer import digest, run


def reject_invalid_tags(pool, profile, helper, tool):
    banks = [pool / "metadata" / f"snapshot_{i}.dat" for i in "AB"]
    blob = pool / "data/blob_000000.dat"
    before = digest(blob)
    original = [bank.read_bytes() for bank in banks]
    # Keep valid checksums so a misplaced shard count cannot masquerade as
    # a torn write. Even a single invalid bank must not trigger a rewrite.
    for bank, contents in zip(banks, original):
        data = bytearray(contents)
        off = 4096 + 136
        assert struct.unpack_from("<Q", data, off)[0] == (2 << 56) | 1
        struct.pack_into("<Q", data, off, (2 << 32) | 1)
        struct.pack_into("<II", data, 24, zlib.crc32(data[4096:8192]), 0)
        struct.pack_into("<I", data, 28, zlib.crc32(data[:4096]))
        bank.write_bytes(data)
        damaged = [b.read_bytes() for b in banks]
        for cmd in ((tool, "check", "--config", profile), (helper, profile, "same")):
            run(*cmd, failure="invalid file extent or shard count")
            assert [b.read_bytes() for b in banks] == damaged
    for bank, contents in zip(banks, original):
        bank.write_bytes(contents)
    run(helper, profile, "same")
    run(tool, "check", "--config", profile)
    assert digest(blob) == before
    print("PASS invalid snapshot tags rejected without rewriting snapshots or KV")


def retry_publication(root, source, spdk, files, tool, copy, verify):
    os.environ["CKV_TEST_CRASH_SNAPSHOT"] = "1"
    try:
        copy(source, spdk, failure="crashed after first snapshot header")
    finally:
        del os.environ["CKV_TEST_CRASH_SNAPSHOT"]
    run(tool, "check", "--config", spdk, failure="degraded SPDK snapshot mirrors")
    assert "missing=0" in copy(source, spdk, "--merge")
    run(tool, "check", "--config", spdk)
    verify(source, spdk)

    copy(spdk, files)
    # A fresh import publishes B first. Model the point right before A's
    # import marker is superseded. Neither verify nor a dry run may repair it.
    first = root / "retry/metadata/snapshot_A.dat"
    with first.open("r+b") as f:
        f.write(b"CascadeKV offline import v1".ljust(4096, bytes(1)))
    verify(spdk, files)
    copy(spdk, files, "--merge", "--dry-run")
    run(tool, "check", "--config", files, failure="degraded file snapshot banks")
    assert "missing=0" in copy(spdk, files, "--merge")
    run(tool, "check", "--config", files)
    verify(spdk, files)
    print("PASS both directions recovered with zero missing keys")
