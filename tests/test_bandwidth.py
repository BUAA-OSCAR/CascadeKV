"""Figure 8 checks using host buffers. No GPUs or SSDs needed."""

import csv
import json
import os
import runpy
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "AE"))
import bandwidth as bw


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
                Path(__file__).resolve().parents[1] / "build/ckv-meta-test",
            )
        )
        worker = meta.with_name("worker_test")
        if not worker.exists():
            self.skipTest("build the native worker test to check its trace")
        subprocess.run([worker, meta, self.root], check=True, timeout=15)
        samples = bw.load(self.root / "rank-0.bin")
        self.assertEqual(samples[:, 0].tolist(), [5 << 20, 3 << 20])
        for _, start, end, copy, done in samples:
            self.assertTrue(0 < start < end <= copy < done)

    def test_single_rank_and_missing_rank(self):
        engine = self.root / "engine.json"
        engine.write_text('{"tensor_parallel_size": 1}')
        self.emit("rank-0", (100, 10, 20, 30, 40), (40, 50, 60, 60, 70))
        [row] = bw.measure(self.root, "cascadekv", "vllm")
        self.assertEqual(row["read_bytes"], 140)
        self.assertEqual(row["ssd_active_s"], 20e-9)
        self.assertEqual(row["either_active_s"], 40e-9)
        engine.write_text('{"tensor_parallel_size": 2}')
        with self.assertRaises(FileNotFoundError):
            bw.measure(self.root, "cascadekv", "vllm")

    def test_two_ranks_and_shared_fence(self):
        self.emit("rank-0", (100, 10, 30, 50, 70), (100, 15, 20, 50, 70))
        self.emit("rank-1", (100, 20, 40, 45, 60), (100, 55, 65, 80, 90))
        [row] = bw.measure(self.root, "cascadekv", "vllm")
        self.assertEqual(row["read_bytes"], 400)
        self.assertEqual(row["ssd_active_s"], 40e-9)
        self.assertEqual(row["gpu_active_s"], 35e-9)
        self.assertEqual(row["either_active_s"], 65e-9)
        self.assertAlmostEqual(row["e2e_gib_s"], 400 / bw.GIB / 65e-9)

    def test_mixed_batch_and_host_only(self):
        self.emit("worker-1", (50, 10, 20, 0, 0), (-100, 1, 45, 40, 45))
        self.emit("worker-2", (-100, 1, 80, 50, 80))
        [row] = bw.measure(self.root, "disk", "vllm")
        self.assertEqual(row["read_bytes"], 50)
        self.assertEqual(row["either_active_s"], 15e-9)

    def test_lmcache_batch_bytes(self):
        patch = Path(bw.__file__).parent / "patches" / "lmcache-v0.4.3.patch"
        helper = "lmcache/v1/ae_bandwidth.py"
        subprocess.run(
            ["git", "apply", f"--include={helper}", patch], cwd=self.root, check=True
        )
        batch_bytes = runpy.run_path(str(self.root / helper))["batch_bytes"]
        backends = {"LocalCPUBackend": None}
        engine = SimpleNamespace(
            save_only_first_rank=False,
            storage_manager=SimpleNamespace(storage_backends=backends),
        )

        def chunk(start, end):
            obj = SimpleNamespace(get_size=lambda: (end - start) * 16)
            return None, obj, start, end

        tail = [chunk(0, 62)]
        self.assertEqual(batch_bytes(engine, tail, 48, 62 * 16), 14 * 16)
        self.assertEqual(batch_bytes(engine, tail, 0, 62 * 16), 62 * 16)
        self.assertEqual(batch_bytes(engine, tail, 64, 62 * 16), 0)
        batch = [chunk(256, 512), chunk(512, 530)]
        self.assertEqual(batch_bytes(engine, batch, 496, 274 * 16), 34 * 16)
        backends["LocalDiskBackend"] = None
        self.assertEqual(batch_bytes(engine, tail, 48, 62 * 16), 62 * 16)
        engine.save_only_first_rank = True
        engine.storage_manager = None
        self.assertEqual(batch_bytes(engine, tail, 48, 62 * 16), 62 * 16)
        self.assertEqual(batch_bytes(engine, tail, 48, 0), 0)

    def test_cpu_has_no_ssd_bandwidth(self):
        self.emit("worker-1", (-100, 1, 50, 10, 50))
        [row] = bw.measure(self.root, "cpu", "vllm")
        self.assertEqual(row["gpu_active_s"], 40e-9)
        self.assertIsNone(row["ssd_gib_s"])
        self.assertEqual(row["read_bytes"], 0)
        self.assertEqual(row["e2e_bytes"], 100)
        self.assertAlmostEqual(row["e2e_gib_s"], 100 / bw.GIB / 40e-9)

    def test_cpu_all_misses(self):
        cpu = self.root / "cpu"
        cpu.mkdir()
        ids = ["online-ae-measure-s00000-t01", "online-ae-measure-s00000-t02"]
        rows = [{"request_id": key} for key in ids]
        (cpu / "requests.json").write_text(json.dumps({"rows": rows}))
        log = cpu / "server.log"
        lines = ["Created backend: LocalCPUBackend"]
        for key in ids:
            lines.append(
                f"Reqid: chatcmpl-{key}-12345678, Total tokens 50000, "
                "LMCache hit tokens: 0, need to load: 0"
            )
        log.write_text("\n".join(lines))
        [row] = bw.measure(cpu, "cpu", "online")
        self.assertIsNone(row["e2e_gib_s"])
        self.assertEqual(row["e2e_bytes"], 0)
        bw.report(self.root, ["cpu"], "online")
        with (self.root / "bandwidth.csv").open() as f:
            self.assertEqual(next(csv.DictReader(f))["e2e_gib_s"], "N/A")
        for invalid in (
            lines[:-1],
            lines[1:],
            [*lines, "Retrieved 256 tokens"],
            [lines[0], lines[1], lines[2].replace("hit tokens: 0", "hit tokens: 256")],
        ):
            log.write_text("\n".join(invalid))
            with self.assertRaisesRegex(ValueError, "no LMCache trace"):
                bw.measure(cpu, "cpu", "online")

    def test_offline_cpu_miss_needs_complete_evidence(self):
        (self.root / "requests.json").write_text('{"rows":[{"request_id":"0-7"}]}')
        with self.assertRaisesRegex(ValueError, "no LMCache trace"):
            bw.measure(self.root, "cpu", "vllm")
        (self.root / "engine.log").write_text(
            "Created backend: LocalCPUBackend\n"
            "Reqid: 0-abcdef12, Total tokens 100000, "
            "LMCache hit tokens: 0, need to load: 0\n"
        )
        [row] = bw.measure(self.root, "cpu", "vllm")
        self.assertIsNone(row["e2e_gib_s"])
        with self.assertRaisesRegex(ValueError, "no LMCache trace"):
            bw.measure(self.root, "disk", "vllm")

    def test_cpu_two_ranks_and_mla(self):
        self.emit(
            "worker-1",
            (-100, 1, 40, 10, 40),
            (0, 100, 110, 100, 110),
            (-25, 95, 150, 120, 150),
        )
        self.emit("worker-2", (-50, 2, 50, 20, 50), (0, 95, 155, 130, 155))
        (self.root / "replay_ns.json").write_text("90")
        total, fill, replay = bw.measure(self.root, "cpu", "sharegpt")
        self.assertEqual(
            [x["e2e_bytes"] for x in (total, fill, replay)], [175, 150, 25]
        )
        self.assertEqual(total["either_active_s"], 85e-9)
        self.assertAlmostEqual(fill["e2e_gib_s"], 150 / bw.GIB / 40e-9)
        self.assertAlmostEqual(replay["e2e_gib_s"], 25 / bw.GIB / 45e-9)

    def test_report_preserves_measurements(self):
        cpu = self.root / "cpu"
        cpu.mkdir()
        self.emit("cpu/worker-1", (-100, 1, 50, 10, 50))
        bw.measure(cpu, "cpu", "vllm")
        path = cpu / "bandwidth.json"
        raw = path.read_bytes()
        bw.report(self.root, ["cpu"], "vllm")
        self.assertEqual(path.read_bytes(), raw)
        old = b'[{"case":"cpu","phase":"all","read_bytes":0}]'
        path.write_bytes(old)
        with self.assertRaisesRegex(ValueError, "e2e_bytes"):
            bw.report(self.root, ["cpu"], "vllm")
        self.assertEqual(path.read_bytes(), old)

    def test_sharegpt_phases_and_csv(self):
        self.root.joinpath("gds").mkdir()
        self.emit(
            "gds/worker-1",
            (10, 1, 5, 0, 0),
            (-10, 1, 20, 10, 20),
            (70, 100, 140, 0, 0),
            (-70, 90, 160, 150, 160),
        )
        (self.root / "gds/replay_ns.json").write_text("55")
        tpot = {"all": 12, "fill": 10, "replay": 20}
        rows = bw.measure(self.root / "gds", "gds", "sharegpt", tpot_ms=tpot)
        self.assertEqual([r["tpot_ms"] for r in rows], [12, 10, 20])
        self.assertEqual([r["read_bytes"] for r in rows], [80, 10, 70])
        bw.report(self.root, ["gds"], "sharegpt")
        with (self.root / "bandwidth.csv").open() as f:
            self.assertEqual(
                {r["phase"]: float(r["tpot_ms"]) for r in csv.DictReader(f)}, tpot
            )

    def test_mooncake_excludes_rpc_gap(self):
        self.emit("worker-1", (-100, 1, 500, 400, 500))
        (self.root / "server.log").write_text(
            'log [MOONCAKE_URING_READ_METRICS] {"bytes":4096,"start_ns":10,"end_ns":20}\n'
        )
        [row] = bw.measure(self.root, "mooncake", "vllm")
        self.assertEqual(row["read_bytes"], 4096)
        self.assertEqual(row["either_active_s"], 110e-9)

    def test_mooncake_missing_patch_and_memory_hits(self):
        self.emit("worker-1", (-100, 1, 50, 10, 50))
        log = self.root / "engine.log"
        log.write_text("Mooncake store setup completed successfully\n")
        env = {"AE_BANDWIDTH_DIR": str(self.root), "MOONCAKE_URING_READ_METRICS": "1"}
        with self.assertRaisesRegex(ValueError, "uring_file.cpp"):
            bw.check_mooncake(env)
        with self.assertRaisesRegex(ValueError, "uring_file.cpp"):
            bw.measure(self.root, "mooncake", "vllm")
        self.assertFalse((self.root / "bandwidth.json").exists())
        log.write_text("[MOONCAKE_URING_METRICS_ENABLED]\n")
        bw.check_mooncake(env)
        with self.assertWarnsRegex(UserWarning, "no SSD reads"):
            [row] = bw.measure(self.root, "mooncake", "vllm")
        self.assertEqual(row["read_bytes"], 0)
        self.assertIsNone(row["ssd_gib_s"])

    def test_short_read_invalidates_disk_result(self):
        self.emit("worker-1", (10, 1, 2, 0, 0), (-10, 1, 4, 3, 4))
        (self.root / "short-read").write_text("3/8\n")
        with self.assertRaisesRegex(ValueError, "short disk read"):
            bw.measure(self.root, "disk", "vllm")

    def test_bad_input(self):
        self.emit("worker-1", (10, 1, 2, 0, 0))
        with self.assertRaisesRegex(ValueError, "no GPU"):
            bw.measure(self.root, "disk", "vllm")
        (self.root / "worker-1.bin").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "truncated"):
            bw.measure(self.root, "disk", "vllm")


if __name__ == "__main__":
    unittest.main()
