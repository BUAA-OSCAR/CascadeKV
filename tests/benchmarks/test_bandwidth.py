# SPDX-License-Identifier: Apache-2.0
import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from benchmarks.common import ROOT, bandwidth, write


class Bandwidth(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def emit(self, name, *records):
        (self.root / f"{name}.bin").write_bytes(
            b"".join(struct.pack("<5q", *row) for row in records)
        )

    def test_native_worker_trace(self):
        meta = Path(
            os.getenv(
                "CKV_TEST_META",
                ROOT / "build/ckv-meta-test",
            )
        )
        worker = meta.with_name("worker_test")
        if not worker.exists():
            self.skipTest("build the native worker test to check its trace")
        subprocess.run([worker, meta, self.root], check=True, timeout=15)
        samples = bandwidth.load(self.root / "rank-0.bin")
        self.assertEqual(samples[:, 0].tolist(), [5 << 20, 3 << 20])
        for _, start, end, copy, done in samples:
            self.assertTrue(0 < start < end <= copy < done)

    def test_single_rank_and_missing_rank(self):
        self.emit("rank-0", (100, 10, 20, 30, 40), (40, 50, 60, 60, 70))
        row = bandwidth.measure(self.root, "cascadekv", "vllm_benchmark", 1)[0]
        self.assertEqual(row["read_bytes"], 140)
        self.assertEqual(row["ssd_active_s"], 20e-9)
        self.assertEqual(row["either_active_s"], 40e-9)
        with self.assertRaises(FileNotFoundError):
            bandwidth.measure(self.root, "cascadekv", "vllm_benchmark", 2)[0]

    def test_two_ranks_and_shared_fence(self):
        self.emit("rank-0", (100, 10, 30, 50, 70), (100, 15, 20, 50, 70))
        self.emit("rank-1", (100, 20, 40, 45, 60), (100, 55, 65, 80, 90))
        row = bandwidth.measure(self.root, "cascadekv", "vllm_benchmark", 2)[0]
        self.assertEqual(row["read_bytes"], 400)
        self.assertEqual(row["ssd_active_s"], 40e-9)
        self.assertEqual(row["gpu_active_s"], 35e-9)
        self.assertEqual(row["either_active_s"], 65e-9)
        self.assertAlmostEqual(row["e2e_gib_s"], 400 / bandwidth.GIB / 65e-9)

    def test_shared_read_counts_each_gpu_transfer(self):
        self.emit("rank-0", (100, 10, 20, 20, 30))
        self.emit("rank-1", (0, 0, 0, 25, 45))
        row = bandwidth.measure(self.root, "cascadekv", "vllm_benchmark", 2)[0]
        self.assertEqual(row["read_bytes"], 100)
        self.assertEqual(row["ssd_active_s"], 10e-9)
        self.assertEqual(row["gpu_active_s"], 25e-9)
        self.assertEqual(row["either_active_s"], 35e-9)
        self.emit("rank-1", (0, 10, 20, 25, 45))
        with self.assertRaisesRegex(ValueError, "invalid native read"):
            bandwidth.measure(self.root, "cascadekv", "vllm_benchmark", 2)

    def test_baseline_phases(self):
        # The second copy is a CPU hit. Its interval must not count.
        self.emit("worker-42", (-100, 5, 21, 22, 32), (-50, 33, 34, 35, 39),
                  (-100, 105, 121, 122, 132))
        write(self.root / "replay_ns.json", 100)
        events = [dict(bytes=100, start_ns=i, end_ns=i+10) for i in (10, 110)]
        (self.root / "server.log").write_text("".join(
            "[MOONCAKE_URING_READ_METRICS] " + json.dumps(e) + "\n" for e in events))
        for system in ("mooncake", "lmcache"):
            if system == "lmcache":
                self.emit("worker-42", (100, 10, 20, 0, 0), (-100, 5, 21, 22, 32),
                          (-50, 33, 34, 35, 39), (100, 110, 120, 0, 0), (-100, 105, 121, 122, 132))
            result = bandwidth.measure(self.root, system, "sharegpt", 1)
            self.assertEqual([r["read_bytes"] for r in result], [200, 100, 100])
            self.assertEqual([r["either_active_s"] for r in result], [40e-9, 20e-9, 20e-9])
        (self.root / "short-read").touch()
        with self.assertRaises(ValueError):
            bandwidth.measure(self.root, "lmcache", "sharegpt", 1)
