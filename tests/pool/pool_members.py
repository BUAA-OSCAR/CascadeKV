# SPDX-License-Identifier: Apache-2.0
"""Verify per-member range protection with independent sparse namespaces."""
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from pool_transfer import run


def test(root, spdk):
    mkfs = root / "ckv-mkfs"
    for name in ("ckv-mkfs", "ckv-pool", "ckv-fsck"):
        shutil.copy(spdk / name, root)
    (root / "ckv-pool-spdk").symlink_to(spdk / "pool_spdk_test")
    os.environ.update(CKV_TEST_IMAGE=str(root / "member"), CKV_TEST_MULTI="1")
    devices = [f"0000:a{i}:00.0" for i in range(4)]
    disks = [root / ("member." + d) for d in devices]
    for disk in disks:
        with disk.open("xb") as f:
            f.truncate(6 << 30)

    def profile(name, offset=128, members=devices, size=4):
        p = root / (name + ".json")
        p.write_text(json.dumps(dict(backend="spdk", devices=members, store_gib=size,
                                     offset_mib=offset, shm_id=101,
                                     allow_raw_nvme=True, snapshot_core=1)))
        return p

    def fingerprint():
        # Hash every allocated extent, including both directory copies.
        h = hashlib.sha256()
        for disk in disks:
            with disk.open("rb") as f:
                pos = 0
                while pos < disk.stat().st_size:
                    try:
                        pos = os.lseek(f.fileno(), pos, os.SEEK_DATA)
                    except OSError as e:
                        if e.errno == errno.ENXIO:
                            break
                        raise
                    end = os.lseek(f.fileno(), pos, os.SEEK_HOLE)
                    h.update(str((disk.name, pos, end)).encode())
                    h.update(os.pread(f.fileno(), end - pos, pos))
                    pos = end
        return h.digest()

    def reject(cfg, reason, *args):
        before = fingerprint()
        run(mkfs, "--config", cfg, *args, failure=reason)
        assert fingerprint() == before, (cfg, args)

    def check(cfg, uid):
        assert uid in run(root / "ckv-fsck", "--config", cfg)

    def create(cfg, *args):
        result = run(mkfs, "--config", cfg, *args)
        return result.split("formatted store=")[1].split()[0]

    original = profile("original")
    # The last path would be valid if the first one were silently ignored.
    reject(original, "--config may be specified only once",
           "--config", profile("different", 2048), "--init-device")
    duplicate = root / "duplicate.json"
    duplicate.write_text('{"offset_mib": 2048, ' + original.read_text()[1:])
    reject(duplicate, "duplicate field 'offset_mib'", "--init-device")
    reject(original, "duplicate field 'offset_mib'", "--protect", duplicate, "--init-device")
    misplaced = root / "misplaced.json"
    misplaced.write_text(json.dumps(dict(json.loads(original.read_text()), dry_run=True)))
    reject(misplaced, "command option", "--init-device")
    reject(original, "unrecognized arguments", "--init-device", "--dry")
    reject(original, "unrecognized arguments", "--repair-members")
    reject(original, "unrecognized arguments", "--dry-run", "--create-blobstore")
    print("PASS ambiguous target, duplicate fields, misplaced flags and wrong commands")
    reject(original, "damaged", "-f", "--confirm-store", "0" * 32)
    reject(original, "--init-device required")
    reject(original, "unrecognized arguments", "--create-blobstore", "--init-device")
    reject(original, "--init-device required", "--discard")
    reject(original, "cannot be combined", "--init-device", "-f", "--confirm-store", "0" * 32)
    with disks[-1].open("r+b", buffering=0) as f:
        f.seek(64 << 20)
        f.write(b"old data")
        reject(original, "unregistered nonzero", "--init-device", "--check-zero")
    before = fingerprint()
    run(mkfs, "--config", original, "--init-device", "--dry-run", "--discard")
    assert fingerprint() == before
    uid = create(original, "--init-device")
    with disks[-1].open("rb") as f:
        f.seek(64 << 20)
        assert f.read(8) == b"old data"
    reject(profile("registered", 2048), "already registered", "--init-device")
    print("PASS explicit initialization, optional zero scan, no data scan by default")
    force = ["-f", "--confirm-store", uid]
    reject(original, "--confirm-store may be specified only once",
           "--confirm-store", "0" * 32, *force, "--discard")
    reject(original, "--force requires", "--confirm-store", uid)
    reject(original, "cannot be combined", "--check-zero", *force)
    reject(profile("earlier", 0), "overlaps")
    reject(profile("inside", 129), "overlaps", "--discard")
    reject(profile("secondary", 128, devices[1:]), "overlaps")
    reject(profile("reordered", 128, devices[::-1]), "damaged", *force)
    reject(profile("smaller", 128, devices[:2]), "identity", *force)
    reject(original, "UUID", "--force", "--confirm-store", "0" * 32, "--discard")
    reject(original, "overlaps protected", "--protect", original, *force)
    reject(original, "PCIe device", "--protect",
           profile("bad", 128, [devices[0].upper()]), *force)
    before = fingerprint()
    run(mkfs, "--config", original, "--dry-run", *force, "--discard")
    assert fingerprint() == before
    check(original, uid)
    print("PASS offsets, subset, order, protection, wrong UUID and dry-run")
    fsck = root / "ckv-fsck"
    capacity = disks[0].stat().st_size
    tail = capacity - 4096
    markers = (0, 512 << 10, capacity - (512 << 10), tail)

    def read_records(disk):
        with disk.open("rb") as f:
            return [os.pread(f.fileno(), 4096, pos) for pos in markers]

    def write_records(disk, records):
        with disk.open("r+b") as f:
            for pos, data in zip(markers, records):
                assert os.pwrite(f.fileno(), data, pos) == len(data)

    def repair(cfg, uuid, failure=None):
        before = fingerprint() if failure else None
        run(fsck, "--config", cfg, "--repair-members", "--confirm-store", uuid,
            failure=failure)
        if failure:
            assert fingerprint() == before

    def inspect(cfg, failure=None):
        before = fingerprint()
        out = run(fsck, "--config", cfg, "--check-members", failure=failure)
        assert fingerprint() == before
        return out

    original_records = [read_records(disk) for disk in disks]
    assert "generation=2" in inspect(original)
    zero = bytes(4096)
    for disk in disks:
        write_records(disk, [zero] * 4)
    run(fsck, "--config", original, failure="generation records")
    reject(original, "no registered store", *force)
    for disk, saved in zip(disks, original_records):
        write_records(disk, saved)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        os.environ["CKV_TEST_IMAGE"] = str(Path(temp) / "member")
        for disk in disks:
            with (Path(temp) / disk.name).open("xb") as f:
                f.truncate(capacity)
        different = create(original, "--init-device")
        assert different != uid
        os.environ["CKV_TEST_IMAGE"] = str(root / "member")
        third = disks[2]
        write_records(third, read_records(Path(temp) / third.name))
        reject(original, "UUID", *force)
        run(fsck, "--config", original, failure="wrong store member")
        repair(original, uid, "UUID")
        write_records(third, original_records[2])
    check(original, uid)
    print("PASS mandatory membership and mixed-store rejection")
    neighbor = profile("neighbor", 128 + 1024)
    other = create(neighbor, "--protect", original)
    reject(profile("next", 2304), "unregistered nonzero", "--check-zero")
    current = read_records(third)
    assert current[0] == current[3] and current[1] == current[2]
    assert "generation=4" in inspect(neighbor)
    for indices in [(0,), (3,), (1,), (2,), (0, 1), (2, 3)]:
        copy = list(current)
        for idx in indices:
            copy[idx] = zero
        write_records(third, copy)
        inspect(original, "needs repair")
        reject(original, "member directory", *force, "--discard")
        repair(original, "0" * 32, "UUID")
        repair(original, uid)
        assert read_records(third) == current
        check(original, uid)
        check(neighbor, other)
    old = original_records[2]
    for copy in ([old[0], current[1], current[2], old[3]],
                 [zero, current[1], current[2], zero]):
        write_records(third, copy)
        reject(profile("rollback", 1200, [devices[2]]), "generation mismatch")
        repair(original, uid, "generation mismatch")
        write_records(third, current)
    reject(profile("tail", 5120), "wrong test image size")
    print("PASS head/tail, generation anchors, double rollback and recovery isolation")
    with disks[0].open("r+b", buffering=0) as f:
        f.seek(128 << 20)
        f.write(b"!")
        reject(original, "damaged", *force)
        reject(original, "overlaps")
        f.seek(128 << 20)
        f.write(b"S")
    new = create(original, *force, "--discard")
    assert new != uid
    check(neighbor, other)
    check(original, new)
    reject(original, "UUID", *force)
    print("PASS mirror damage, superblock damage, adjacent store isolation, stale UUID")
    # 32768 stripes over three members leaves the third one stripe shorter.
    odd = profile("odd", 2304, devices[:3])
    third_end = (2304 << 20) + ((4 << 30) // (3 * 131072)) * 131072
    odd_uid = create(odd)
    with disks[2].open("r+b", buffering=0) as f:
        f.seek(third_end - 1)
        f.write(b"XY")
        oid = create(odd, "-f", "--confirm-store", odd_uid, "--discard")
        f.seek(third_end - 1)
        assert f.read(2) == bytes([0, ord("Y")])
    check(odd, oid)
    print("PASS uneven three-member discard boundary")
    # Each member gets tail page, tail witness, head page, head witness.
    # Stop after each write in both the reservation and commit, including
    # boundaries where some drives have finished and others have not.
    per_phase = 4 * len(disks)
    for stop in range(1, 2 * per_phase + 1):
        result = subprocess.run(
            [mkfs, "--config", original, "-f", "--confirm-store", new],
            env=dict(os.environ, CKV_TEST_STOP_AFTER_MEMBER_WRITE=str(stop)),
            capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 86, (stop, result.stdout, result.stderr)
        committed = stop == 2 * per_phase
        report = inspect(original, None if committed else "needs repair")
        if stop <= per_phase:
            if stop == 1:
                reject(original, "member directory", "-f", "--confirm-store", new)
            repair(original, new)
        else:
            pending = report.split("store=")[1].split()[0]
            assert pending != new
            repair(original, new, "UUID does not match")
            if not committed:
                repair(original, pending)
            new = pending
        check(original, new)
        check(neighbor, other)
        print(f"PASS interrupted replacement after member write {stop}/{2 * per_phase}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="ckv-members-") as tmp:
        test(Path(tmp), Path(sys.argv[1]).resolve())
