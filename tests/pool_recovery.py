# SPDX-License-Identifier: Apache-2.0
"""Exercise snapshot upgrade and interrupted publication in private test pools."""

import os
import struct
import zlib

from pool_transfer import digest, run


def page_tags(bank, *, legacy=False):
    """Read the real wire records, independently of the implementation codec."""
    data = bytearray(bank.read_bytes())
    count = struct.unpack_from("<I", data, 16)[0]
    assert count == 2
    tags = []
    for index in range(count):
        off = 4096 + 144 * index + 136
        tag = struct.unpack_from("<Q", data, off)[0]
        tags.append(tag)
        if legacy:
            extent = tag & 0xFFFFFFFF
            struct.pack_into("<Q", data, off, ((tag >> 56) << 32) | extent)
    if legacy:
        struct.pack_into("<II", data, 24, zlib.crc32(data[4096:8192]), 0)
        struct.pack_into("<I", data, 28, zlib.crc32(data[:4096]))
        bank.write_bytes(data)
    return tags


def upgrade_pages(pool, profile, helper, tool):
    banks = [pool / "metadata" / f"snapshot_{i}.dat" for i in "AB"]
    blob = pool / "data/blob_000000.dat"
    before = digest(blob)
    expected = [(2 << 56) | 1, (2 << 56) | 2]
    for bank in banks:
        assert page_tags(bank, legacy=True) == expected
    old = [bank.read_bytes() for bank in banks]
    run(tool, "check", "--config", profile)
    assert [bank.read_bytes() for bank in banks] == old
    run(helper, profile, "same")
    assert all(page_tags(bank) == expected for bank in banks)
    # Replay a crash after committing B (generation 3), before replacing A.
    banks[0].write_bytes(old[0])
    run(helper, profile, "same")
    assert all(page_tags(bank) == expected for bank in banks)
    run(tool, "check", "--config", profile)
    assert digest(blob) == before
    print("PASS old page snapshots, read-only check, interrupted upgrade, unchanged KV")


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
