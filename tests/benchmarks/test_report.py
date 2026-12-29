# SPDX-License-Identifier: Apache-2.0
import shutil
import tempfile
import unittest
from pathlib import Path

from benchmarks.common import read, write
from benchmarks.report import compare


class Report(unittest.TestCase):
    def test_report_checks_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [dict(request_id=str(i), sha256="a", prefill_ms=1, ttft_ms=2, tpot_ms=3)
                    for i in range(90)]
            paths = [root / name for name in ("lmcache", "mooncake")]
            for p in paths:
                p.mkdir()
                write(p / "run.json", dict(system=p.name, backend=p.name, model="m",
                             workload="vllm_benchmark", gpus="0", numa_node=0))
                write(p / "engine.json", dict(kv_transfer_config={}, async_scheduling=False,
                             enable_prefix_caching=True))
                write(p / "benchmark.json", dict(io=dict(cores=[0], snapshot_core=1)))
                write(p / "lmcache.yaml", dict(enable_async_loading=False))
                write(p / "requests.json", rows)
                write(p / "bandwidth.json", [dict(case=p.name, backend=p.name, phase="all",
                             read_bytes=123, ssd_gib_s=2, e2e_gib_s=1)])
            self.assertIsNone(compare(paths)[0]["total_time_s"])
            write(paths[0] / "timing.json", {"all": [1, 4_000_000_001]})
            timed, legacy = compare(paths)
            self.assertEqual(timed["total_time_s"], 4)
            self.assertEqual(timed["workload_time_s"], 4)
            self.assertIsNone(legacy["workload_time_s"])
            ref = root / "cascadekv"
            ref.mkdir()
            write(ref / "run.json", dict(read(paths[0] / "run.json"),
                         system="cascadekv", backend="io_uring"))
            engine = read(paths[0] / "engine.json")
            engine["kv_transfer_config"]["kv_connector_extra_config"] = dict(
                async_restore=True
            )
            write(ref / "engine.json", engine)
            write(ref / "benchmark.json", read(paths[0] / "benchmark.json"))
            write(ref / "requests.json", [dict(r, prefill_ms=0.75) for r in rows])
            write(ref / "bandwidth.json", [dict(case="cascadekv", backend="io_uring",
                         phase="all", read_bytes=123, ssd_gib_s=2, e2e_gib_s=1)])
            result = compare([ref, *paths])
            self.assertEqual([r["async_restore"] for r in result], [True, False, False])
            self.assertEqual([r["cascadekv_gain_pct"] for r in result], [None, 25, 25])
            old = root / "sync"
            shutil.copytree(ref, old)
            extra = engine["kv_transfer_config"]["kv_connector_extra_config"]
            extra["async_restore"] = False
            write(old / "engine.json", engine)
            self.assertFalse(compare([old, *paths])[0]["async_restore"])
            with self.assertRaisesRegex(ValueError, "separately"):
                compare([ref, old])
            extra["async_restore"] = True
            engine["kv_transfer_config"]["kv_connector_extra_config"]["stage"] = "full"
            write(ref / "engine.json", engine)
            with self.assertRaisesRegex(ValueError, "stage"):
                compare([ref, *paths])
            rows[0]["sha256"] = "other"
            write(paths[0] / "requests.json", rows)
            with self.assertRaises(ValueError):
                compare(paths)
