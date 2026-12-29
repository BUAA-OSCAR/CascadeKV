# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual service with temporary files or the in-memory test device."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest


class MetadataSocket(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="ckv-sock-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "meta.sock"
        self.lock = self.root / "meta.sock.lock"
        self.log = self.root / "meta.log"
        model = self.root / "config.json"
        model.write_text(json.dumps(dict(num_hidden_layers=1, num_attention_heads=1, head_dim=128)))
        cores = sorted(os.sched_getaffinity(0))
        io = dict(ranks=1, capacity=2, model_config=str(model), read_priority=False)
        if backend == "io_uring":
            io.update(backend=backend, storage_path=str(self.root / "pool"),
                      cores=cores[:1], snapshot_core=cores[1])
        else:
            io.update(allow_raw_nvme=True, pool_name="test", devices=["ffff:ff:1f.7"],
                      cores=[0], snapshot_core=1, offset_mib=1, shm_id=1)
        config = self.root / "io.json"
        config.write_text(json.dumps(io))
        self.command = [exe, config, self.path]

    def start(self):
        with self.log.open("w") as log:
            proc = subprocess.Popen(self.command, stderr=log)
        self.addCleanup(self.stop_if_running, proc)
        # A stale socket already exists before the new service has started.
        until = time.monotonic() + 8
        while proc.poll() is None and time.monotonic() < until:
            if "CascadeKV metadata ready" in self.log.read_text():
                return proc
            time.sleep(0.01)
        self.fail(self.log.read_text())

    @staticmethod
    def stop_if_running(proc):
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    def reject(self, reason):
        proc = subprocess.run(self.command, stderr=subprocess.PIPE, text=True, timeout=8)
        self.assertNotEqual(proc.returncode, 0, proc.stderr)
        self.assertIn(reason, proc.stderr)
        return proc.stderr

    def listener(self, kind=socket.SOCK_SEQPACKET):
        sock = socket.socket(socket.AF_UNIX, kind)
        self.addCleanup(sock.close)
        sock.bind(str(self.path))
        if kind == socket.SOCK_SEQPACKET:
            sock.listen()
        return sock

    def connect(self):
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
            client.settimeout(2)
            client.connect(str(self.path))

    def test_restart_and_exclusion(self):
        first = self.start()
        lock_id = self.lock.stat().st_ino
        self.assertEqual(self.lock.stat().st_mode & 0o777, 0o600)
        err = self.reject("lock metadata socket")
        self.assertNotIn("staging_budget_bytes", err)
        self.connect()
        self.stop_if_running(first)
        self.assertTrue(self.path.is_socket())
        second = self.start()
        self.assertIn("removed stale metadata socket", self.log.read_text())
        self.connect()
        second.terminate()
        self.assertEqual(second.wait(timeout=5), 0)
        self.assertFalse(self.path.exists())
        self.assertEqual(self.lock.stat().st_ino, lock_id)

    def test_concurrent_restart(self):
        self.stop_if_running(self.start())
        processes = []
        for i in range(2):
            log = self.root / f"restart-{i}.log"
            with log.open("w") as stream:
                p = subprocess.Popen(self.command, stderr=stream)
            self.addCleanup(self.stop_if_running, p)
            processes.append((p, log))
        until = time.monotonic() + 8
        while time.monotonic() < until:
            ready = [p for p, log in processes if "metadata ready" in log.read_text()]
            failed = [p for p, log in processes if p.poll() and "lock metadata socket" in log.read_text()]
            if len(ready) == len(failed) == 1:
                self.connect()
                ready[0].terminate()
                self.assertEqual(ready[0].wait(timeout=5), 0)
                return
            time.sleep(0.01)
        self.fail([log.read_text() for _, log in processes])

    def test_shared_directory(self):
        self.stop_if_running(self.start())
        self.root.chmod(0o755)
        self.reject("unverified metadata socket")
        self.assertTrue(self.path.is_socket())

    def test_foreign_paths(self):
        self.path.write_text("keep")
        self.reject("unverified metadata socket")
        self.assertEqual(self.path.read_text(), "keep")
        self.path.unlink()
        self.path.symlink_to(self.root / "config.json")
        self.reject("unverified metadata socket")
        self.assertTrue(self.path.is_symlink())
        self.path.unlink()
        self.listener().close()
        self.reject("unverified metadata socket")
        self.assertTrue(self.path.is_socket())

    def test_lock_paths(self):
        target = self.root / "target"
        target.write_text("keep")
        target.chmod(0o600)
        self.lock.symlink_to(target)
        self.reject("metadata socket lock")
        self.lock.unlink()
        os.link(target, self.lock)
        self.reject("unsafe metadata socket lock")
        self.lock.unlink()
        target.rename(self.lock)
        self.reject("unrecognized metadata socket lock")
        self.assertEqual(self.lock.read_text(), "keep")

    def test_replaced_during_shutdown(self):
        proc = self.start()
        self.path.unlink()
        self.listener()
        proc.terminate()
        self.assertEqual(proc.wait(timeout=5), 0)
        self.connect()
        self.reject("unverified metadata socket")
        self.connect()

    def test_changed_lock_blocks_cleanup(self):
        proc = self.start()
        self.lock.rename(self.root / "original.lock")
        self.lock.write_text("replacement")
        proc.terminate()
        self.assertEqual(proc.wait(timeout=5), 0)
        self.assertTrue(self.path.is_socket())
        self.assertEqual(self.lock.read_text(), "replacement")

    def test_probe_must_confirm_refusal(self):
        for kind in (socket.SOCK_SEQPACKET, socket.SOCK_DGRAM):
            with self.subTest(kind=kind):
                self.listener(kind)
                # Simulate matching bookkeeping without a cooperating lock holder.
                st = self.path.stat()
                sec, ns = divmod(st.st_ctime_ns, 10**9)
                self.lock.write_text(f"ckv-meta-v1 {st.st_dev} {st.st_ino} {sec} {ns}\n")
                self.lock.chmod(0o600)
                self.reject("live or probe inconclusive")
                self.assertTrue(self.path.is_socket())
                self.path.unlink()


if __name__ == "__main__":
    exe, backend = sys.argv[1:]
    unittest.main(argv=sys.argv[:1])
