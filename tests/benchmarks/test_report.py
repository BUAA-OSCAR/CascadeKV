# SPDX-License-Identifier: Apache-2.0
import shutil
import tempfile
import unittest
from pathlib import Path

from benchmarks.common import baselines, read, write
from benchmarks.report import compare


class Report(unittest.TestCase):
    def test_report_checks_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [dict(request_id=str(i), sha256="a", prefill_ms=1, ttft_ms=2, tpot_ms=3)
                    for i in range(90)]
            io = dict(cores=[0, 1], snapshot_core=2, capacity_gib=257, ranks=2)
            paths = [root / name for name in ("lmcache", "mooncake")]
            for p in paths:
                p.mkdir()
                write(p / "run.json", dict(system=p.name, backend=p.name, model="m",
                             workload="vllm_benchmark", gpus="0,1", numa_node=0, ranks=2))
                write(p / "engine.json", dict(kv_transfer_config={}, async_scheduling=False,
                             enable_prefix_caching=True, tensor_parallel_size=2))
                write(p / "benchmark.json", dict(io=io))
                profile, env = baselines.profile(p.name, p, io)
                write(p / "lmcache.yaml", profile)
                if p.name == "mooncake":
                    write(p / "offload.json", env)
                write(p / "requests.json", rows)
                write(p / "bandwidth.json", [dict(case=p.name, backend=p.name, phase="all",
                             read_bytes=123, ssd_gib_s=2, e2e_gib_s=1)])
            self.assertIsNone(compare(paths)[0]["total_time_s"])
            manifest = paths[0] / "run.json"
            original = read(manifest)
            for accelerator, model in (("hip", "MI210"), ("cuda", "A100")):
                write(manifest, dict(original, accelerator=accelerator, gpu_models=[model]))
                with self.assertRaisesRegex(ValueError, "placement"):
                    compare(paths)
            write(manifest, original)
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
            write(ref / "benchmark.json", dict(io=io))
            write(ref / "io.json", io)
            write(ref / "requests.json", [dict(r, prefill_ms=0.75) for r in rows])
            write(ref / "bandwidth.json", [dict(case="cascadekv", backend="io_uring",
                         phase="all", read_bytes=123, ssd_gib_s=2, e2e_gib_s=1)])
            legacy_rows = compare([ref, *paths])
            self.assertTrue(all(r["cascadekv_gain_pct"] is None for r in legacy_rows))
            self.assertEqual([r["capacity_gib"] for r in legacy_rows], [257] * 3)
            # The old baseline could silently use 1 TiB despite the template.
            lmcache, mooncake = paths
            for file, field, wrong in (
                (lmcache / "lmcache.yaml", "max_local_disk_size", 512),
                (mooncake / "offload.json", "MOONCAKE_OFFLOAD_BUCKET_MAX_PHYSICAL_BYTES", "1"),
                (ref / "io.json", "capacity_gib", 1024),
                (ref / "run.json", "capacity_gib", 1024),
            ):
                with self.subTest(file=file):
                    saved = read(file)
                    write(file, dict(saved, **{field: wrong}))
                    with self.assertRaisesRegex(ValueError, "SSD capacity"):
                        compare([ref, *paths])
                    write(file, saved)
            for p in [ref, *paths]:
                run = read(p / "run.json")
                run.update(cpu_affinity="2,3", initial_cache_state="cold", capacity_gib=257)
                if p == ref:
                    run.update(initial_committed_blocks=0)
                write(p / "run.json", run)
                if p == ref:
                    with self.assertRaisesRegex(ValueError, "CPU affinity"):
                        compare([ref, *paths])
            result = compare([ref, *paths])
            self.assertEqual([r["async_restore"] for r in result], [True, False, False])
            self.assertEqual([r["cascadekv_gain_pct"] for r in result], [None, 25, 25])
            self.assertEqual(result[0]["cpu_affinity"], "2,3")
            self.assertEqual(result[0]["initial_committed_blocks"], 0)
            self.assertEqual(result[1]["initial_cache_state"], "cold")
            original = read(ref / "run.json")
            smaller = root / "smaller"
            shutil.copytree(ref, smaller)
            smaller_io = dict(io, capacity_gib=256)
            write(smaller / "benchmark.json", dict(io=smaller_io))
            write(smaller / "io.json", smaller_io)
            write(smaller / "run.json", dict(original, capacity_gib=256))
            with self.assertRaisesRegex(ValueError, "SSD capacity differs"):
                compare([smaller, *paths])
            for change in [dict(cpu_affinity="2,3,4"),
                           dict(initial_cache_state="populated", initial_committed_blocks=5),
                           dict(initial_cache_state="populated")]:
                with self.subTest(change=change):
                    write(ref / "run.json", dict(original, **change))
                    with self.assertRaisesRegex(ValueError, "CPU affinity|initial cache"):
                        compare([ref, *paths])
            write(ref / "run.json", original)
            reopened = root / "reopened"
            shutil.copytree(ref, reopened)
            spdk = dict(original, backend="spdk", pool_name="test", create_pool=False,
                        initial_cache_state="populated", initial_committed_blocks=5)
            write(reopened / "run.json", spdk)
            data = read(reopened / "bandwidth.json")
            data[0]["backend"] = "spdk"
            write(reopened / "bandwidth.json", data)
            with self.assertRaisesRegex(ValueError, "initial cache state"):
                compare([reopened, *paths])
            repeat = root / "repeat"
            shutil.copytree(reopened, repeat)
            checked = compare([reopened, repeat])[0]
            self.assertIs(checked["create_pool"], False)
            self.assertEqual(checked["initial_committed_blocks"], 5)
            write(repeat / "run.json", dict(spdk, initial_committed_blocks=7))
            with self.assertRaisesRegex(ValueError, "initial cache state"):
                compare([reopened, repeat])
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
