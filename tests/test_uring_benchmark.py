"""Host checks for the shared benchmark runner."""

import os
import json
import runpy
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "benchmarks")
)
import replay
import bandwidth
from benchmark import configure, select_storage, meta_command


def sizes(name):
    return (1, 2, 4, 8) if name == "deepseek-v2-lite" else (1, 2)


def templates(name):
    return ["benchmark.json" if tp == 1 else f"benchmark-tp{tp}.json" for tp in sizes(name)]


class Capacity(unittest.TestCase):
    def test_templates(self):
        root = Path(__file__).resolve().parents[1] / "examples"
        for name, model in (
            ("qwen2.5-14b", "qwen2.5"),
            ("deepseek-v2-lite", "deepseek"),
        ):
            for filename in templates(name):
                cfg = replay.read(root / name / filename)
                io, engine, _ = configure(cfg, root, root, root / "sock", model)
                opts = engine["kv_transfer_config"]["kv_connector_extra_config"]
                self.assertEqual(engine["tensor_parallel_size"], io["ranks"])
                self.assertEqual(cfg["io"]["capacity_gib"], 1024)
                self.assertNotIn("staging_gib", io)
                self.assertEqual(io["capacity_gib"], 1024)
                self.assertNotIn("capacity", opts)
                self.assertNotIn("block_bytes", io)

    def test_unsupported_tp(self):
        root = Path(__file__).resolve().parents[1]
        cfg = replay.read(root / "examples/deepseek-v2-lite/benchmark-tp4.json")
        for tp in (3, 5, 6, 7, 16):
            cfg["io"]["ranks"] = tp
            with self.assertRaisesRegex(ValueError, "requires TP"):
                configure(cfg, root, root, root / "sock", "deepseek")

    def test_identical_workload(self):
        root = Path(__file__).resolve().parents[1]
        spdk = replay.read(root / "benchmarks/spdk.json")
        for name, model in (("qwen2.5-14b", "qwen2.5"), ("deepseek-v2-lite", "deepseek")):
            for filename in templates(name):
                cfg = replay.read(root / "examples" / name / filename)
                cfg["io"]["staging_gib"] = (
                    17  # Explicit instance budget survives backend selection.
                )
                cfg["io"]["chunk_sizing"] = {"file_only": True}
                a, engine, env = configure(cfg, root, root, root / "sock", model)
                other = select_storage(cfg, spdk)
                b, engine2, env2 = configure(other, root, None, root / "sock", model)
                self.assertEqual(a["staging_gib"], 17)
                self.assertEqual(engine, engine2)
                self.assertEqual(env, env2)
                self.assertNotIn("storage_path", b)
                self.assertNotIn("chunk_sizing", b)
                self.assertEqual(b["backend"], "spdk")
                self.assertEqual(a["read_qd"], 32)
                self.assertEqual(b["read_qd"], 4)
                self.assertTrue(b["pool_name"].endswith("-vllm_benchmark"))
                for key in ("capacity_gib", "ranks", "staging_gib", "cores"):
                    self.assertEqual(a[key], b[key])
                with self.assertRaises(ValueError):
                    meta_command("meta", "p", "s", b)
                b.update(allow_raw_nvme=True, devices=["0000:01:00.0"])
                self.assertEqual(meta_command("meta", "p", "s", b), ["meta", "p", "s"])
                with self.assertRaisesRegex(ValueError, "named pool"):
                    meta_command("meta", "p", "s", dict(b, pool_name=""))
                with self.assertRaises(ValueError):
                    select_storage(cfg, dict(spdk, ranks=1))

    def test_named_pools(self):
        root = Path(__file__).resolve().parents[1]
        cfg = replay.read(root / "examples/qwen2.5-14b/benchmark.json")
        spdk = replay.read(root / "benchmarks/spdk.json")
        custom = dict(spdk, pool_name="existing", store_gib=2048)
        io = select_storage(cfg, custom)["io"]
        self.assertEqual((io["pool_name"], io["store_gib"], io["read_qd"]), ("existing", 2048, 4))
        self.assertEqual(select_storage(dict(cfg, io=dict(io, read_qd=32)))["io"]["read_qd"], 4)
        self.assertEqual(cfg["io"]["read_qd"], 32)
        for name in ("", "..", "a/b", "x" * 96, 1):
            with self.assertRaisesRegex(ValueError, "pool_name"):
                select_storage(cfg, dict(spdk, pool_name=name))

    def test_cli_previews(self):
        root = Path(__file__).resolve().parents[1]
        runner = root / "benchmarks/benchmark.py"
        def preview(*args):
            return json.loads(subprocess.check_output(
                [sys.executable, runner, "--dry-run", *args], cwd=root))
        for model, folder in (("qwen2.5", "qwen2.5-14b"),
                              ("deepseek", "deepseek-v2-lite")):
            for filename in templates(folder):
                args = ["--model", model, "--config", root / "examples" / folder / filename,
                        "--output", root / "build/dry-run-preview"]
                files = preview(*args)
                raw = preview(*args, "--spdk-profile", root / "benchmarks/spdk.json")
                self.assertEqual(files["engine"], raw["engine"])
                self.assertEqual(files["prompt_tokens"], raw["prompt_tokens"])
                self.assertFalse(raw["create_pool"])
                self.assertTrue(raw["async_restore"])
                self.assertEqual(raw["read_qd"], 4)
                self.assertEqual(raw["io"]["read_qd"], 4)
                self.assertEqual(files["io"]["read_qd"], 32)
                self.assertEqual(raw["pool_name"], raw["io"]["pool_name"])
                chat = preview(*args, "--workload", "sharegpt", "--create-pool",
                               "--spdk-profile", root / "benchmarks/spdk.json")
                self.assertTrue(chat["create_pool"])
                self.assertNotEqual(chat["pool_name"], raw["pool_name"])
                self.assertNotIn("store_gib", chat["io"])
                self.assertFalse(raw["io"]["allow_raw_nvme"])
                self.assertNotIn("storage_path", raw["io"])
                self.assertIn("storage_path", files["io"])

        for opts in (["--create-pool"], ["--spdk-profile", root / "benchmarks/spdk.json",
                                         "--create-blobstore"]):
            result = subprocess.run([sys.executable, runner, "--dry-run", *opts], capture_output=True)
            self.assertEqual(result.returncode, 2)
        custom = preview("--model", "/weights/llama", "--config",
                         root / "examples/qwen2.5-14b/benchmark.json")
        self.assertEqual(custom["io"]["model_config"], "/weights/llama/config.json")
        self.assertEqual(custom["workload"], "vllm_benchmark")
        self.assertNotIn("block_bytes", custom["io"])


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

    def test_baseline_phases(self):
        # The second copy is a CPU hit. Its interval must not count.
        self.emit("worker-42", (-100, 5, 21, 22, 32), (-50, 33, 34, 35, 39),
                  (-100, 105, 121, 122, 132))
        replay.write(self.root / "replay_ns.json", 100)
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

    def test_file_benchmark_prompts(self):
        prompts, order = replay.offline_inputs(32)
        self.assertEqual(len(prompts), 30)
        self.assertEqual({len(row) for row in prompts}, {32})
        self.assertEqual(sorted(order), sorted(list(range(30)) * 3))
        self.assertEqual(replay.offline_inputs(33)[1], order)
        self.assertEqual(replay.VLLM_PROMPT_TOKENS, 100_000)

    def test_offline_timing(self):
        prompts = [[4], [7]]
        order = [1, 0, 0]

        class Engine:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def generate(self, batch, params):
                self.assertions = (batch, params)
                return [
                    SimpleNamespace(
                        finished=True,
                        prompt_token_ids=item["prompt_token_ids"],
                        metrics=SimpleNamespace(
                            queued_ts=1,
                            scheduled_ts=3,
                            first_token_ts=3.25,
                            last_token_ts=7,
                        ),
                        outputs=[SimpleNamespace(token_ids=[1] * 16)],
                    )
                    for item in batch
                ]

        with (
            patch.dict(
                sys.modules, {"vllm": SimpleNamespace(LLM=Engine, SamplingParams=dict)}
            ),
            patch.object(replay, "offline_inputs", return_value=(prompts, order)),
        ):
            with patch.object(replay.time, "monotonic_ns", side_effect=[10, 2_500_000_010]):
                rows, timing = replay.offline({})
        self.assertEqual(replay.phase_times("vllm_benchmark", timing)["all"],
                         {"total_time_s": 2.5, "workload_time_s": 2.5})
        self.assertEqual([row["prefill_ms"] for row in rows], [250] * 3)
        self.assertEqual([row["ttft_ms"] for row in rows], [2250] * 3)
        self.assertEqual([row["tpot_ms"] for row in rows], [250] * 3)
        self.assertEqual([row["request_id"] for row in rows], ["0-1", "1-0", "2-0"])



class Examples(unittest.TestCase):
    def test_unsupported_tp(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "service"
            args = [sys.executable, examples / "prepare.py", examples / "deepseek-v2-lite",
                    "--model-dir", temp, "--output", dest, "--spdk", "--tp", "3"]
            result = subprocess.run(args, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("requires TP", result.stderr)
            self.assertFalse(dest.exists())

    def test_service_profiles(self):
        root = Path(__file__).resolve().parents[1] / "examples"
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp).resolve()
            (base / "config.json").write_text("{}")
            for name in ("qwen2.5-14b", "deepseek-v2-lite"):
                for tp in sizes(name):
                    for backend in ("spdk", "io_uring"):
                        dest = base / f"{name}-{tp}-{backend}"
                        args = [sys.executable, "-B", root / "prepare.py", root / name,
                                "--model-dir", base, "--output", dest, "--tp", str(tp)]
                        args += ["--spdk"] if backend == "spdk" else ["--storage-path", base / "pool"]
                        subprocess.check_output(args)
                        io = replay.read(dest / "io.json")
                        extra = replay.read(dest / "connector.json")["kv_connector_extra_config"]
                        self.assertEqual(io["backend"], backend)
                        self.assertEqual(io["ranks"], tp)
                        self.assertNotIn("staging_gib", io)
                        self.assertEqual(io["capacity_gib"], 1024)
                        self.assertEqual(io["model_config"], str(base / "config.json"))
                        self.assertNotIn("block_bytes", io)
                        self.assertEqual(extra["io_config"], str(dest / "io.json"))
                        self.assertEqual(extra["metadata_socket"], str(dest / "metadata.sock"))
                        self.assertNotIn("stage", extra)
                        self.assertTrue(extra["async_restore"])
                        if backend == "spdk":
                            self.assertFalse(io["allow_raw_nvme"])
                            self.assertNotIn("storage_path", io)
                        else:
                            self.assertNotIn("devices", io)
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)
            self.assertFalse((base / "pool").exists())

    def test_systems_and_workloads(self):
        import baselines
        for ranks in (1, 2):
            for system in ("lmcache", "mooncake"):
                profile, env = baselines.profile(system, Path("pool"), ranks)
                self.assertEqual(profile["lookup_server_worker_ids"], list(range(ranks)))
                self.assertFalse(profile["enable_async_loading"])
                if system == "mooncake":
                    self.assertEqual(profile["max_local_cpu_size"], 10)
                    self.assertEqual(env["MOONCAKE_URING_READ_METRICS"], "1")
                else:
                    self.assertEqual(profile["max_local_disk_size"] * ranks, 1024)
        runner = Path(__file__).resolve().parents[1] / "benchmarks/benchmark.py"
        for workload in ("vllm_benchmark", "sharegpt"):
            engines = []
            for system in ("cascadekv", "lmcache", "mooncake"):
                command = [sys.executable, "-B", runner, "--dry-run", "--workload",
                           workload, "--system", system]
                preview = json.loads(subprocess.check_output(command))
                engine = preview["engine"]
                connector = engine.pop("kv_transfer_config")
                engines.append(engine)
                self.assertEqual(preview["workload"], workload)
                if system == "cascadekv":
                    self.assertTrue(connector["kv_connector_extra_config"]["async_restore"])
                    self.assertFalse(engine["async_scheduling"])
                else:
                    self.assertNotIn("io", preview)
                    self.assertEqual(connector["kv_connector"], "LMCacheConnectorV1")
                    self.assertNotEqual(subprocess.run(
                        command + ["--create-pool"], capture_output=True).returncode, 0)
            self.assertEqual(engines, [engines[0]] * 3)

    def test_sharegpt_wall_time(self):
        second = 1_000_000_000
        timing = {"fill": [second, 7 * second], "replay": [18 * second, 20 * second]}
        rows = [
            dict(request_id=f"online-ae-{tag}-s{i:05d}-t01", sha256="x",
                 prefill_ms=1, ttft_ms=2, tpot_ms=3)
            for tag, count in [("populate", 17402), ("measure", 324)] for i in range(count)
        ]
        summary = replay.summarize(rows, "sharegpt", timing)
        self.assertEqual(summary["total_time_s"], 19)
        self.assertEqual(summary["workload_time_s"], 8)
        self.assertEqual(summary["phases"]["fill"]["total_time_s"], 6)
        self.assertEqual(summary["phases"]["replay"]["total_time_s"], 2)
        for bad in ({"fill": [1, 2]}, {"fill": [2, 1], "replay": [3, 4]},
                    {"fill": [1, 3], "replay": [2, 4]}):
            with self.assertRaises(ValueError):
                replay.phase_times("sharegpt", bad)

    def test_replay_clock(self):
        import asyncio
        from unittest.mock import AsyncMock, MagicMock

        http = MagicMock()
        tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **kw: [1])
        sessions = [dict(id="a", user_turns=["one", "two"])]
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(sys.modules, {"aiohttp": http}),
            patch.object(replay, "chat", new=AsyncMock(return_value="ok")),
            patch.object(replay.time, "monotonic_ns", side_effect=[10, 20, 45]),
        ):
            prompts, span = asyncio.run(replay.replay(
                "test", tokenizer, sessions, "populate", Path(temp) / "history.json"))
        self.assertEqual(len(prompts), 2)
        self.assertEqual(span, [10, 45])

    def test_sharegpt(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source"
            replay.write(path, [
                dict(id=i, conversations=[{"from": "human", "value": s} for s in turns])
                for i, turns in enumerate([["too few"], ["a", "b"], ["abc", "c"]])
            ])
            self.assertEqual([s["id"] for s in replay.prepare(path, 2)], [2, 1])
            with self.assertRaises(ValueError):
                replay.check_source(path)
            key = "online-ae-measure-s00001-t01"
            event = dict(request_id=key, prompt_tokens=3, generation_tokens=16,
                         prefill_seconds=0.25, queue_seconds=0.125, decode_seconds=1.5)
            path.write_text(replay.MARKER + json.dumps(event))
            row, = replay.online_rows(path, {key: (3, "hash")})
            self.assertEqual((row["prefill_ms"], row["ttft_ms"], row["tpot_ms"]), (250, 375, 100))
            with self.assertRaises(ValueError):
                replay.online_rows(path, {key: (4, "hash")})

    def test_report_checks_inputs(self):
        # LongQA has a different report.py and may already be loaded in this process.
        compare = runpy.run_path(str(Path(replay.__file__).with_name("report.py")))["compare"]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [dict(request_id=str(i), sha256="a", prefill_ms=1, ttft_ms=2, tpot_ms=3)
                    for i in range(90)]
            paths = [root / name for name in ("lmcache", "mooncake")]
            for p in paths:
                p.mkdir()
                replay.write(p / "run.json", dict(system=p.name, backend=p.name, model="m",
                             workload="vllm_benchmark", gpus="0", numa_node=0))
                replay.write(p / "engine.json", dict(kv_transfer_config={}, async_scheduling=False,
                             enable_prefix_caching=True))
                replay.write(p / "benchmark.json", dict(io=dict(cores=[0], snapshot_core=1)))
                replay.write(p / "lmcache.yaml", dict(enable_async_loading=False))
                replay.write(p / "requests.json", rows)
                replay.write(p / "bandwidth.json", [dict(case=p.name, backend=p.name, phase="all",
                             read_bytes=123, ssd_gib_s=2, e2e_gib_s=1)])
            self.assertIsNone(compare(paths)[0]["total_time_s"])
            replay.write(paths[0] / "timing.json", {"all": [1, 4_000_000_001]})
            timed, legacy = compare(paths)
            self.assertEqual(timed["total_time_s"], 4)
            self.assertEqual(timed["workload_time_s"], 4)
            self.assertIsNone(legacy["workload_time_s"])
            ref = root / "cascadekv"
            ref.mkdir()
            replay.write(ref / "run.json", dict(replay.read(paths[0] / "run.json"),
                         system="cascadekv", backend="io_uring"))
            engine = replay.read(paths[0] / "engine.json")
            engine["kv_transfer_config"]["kv_connector_extra_config"] = dict(
                async_restore=True
            )
            replay.write(ref / "engine.json", engine)
            replay.write(ref / "benchmark.json", replay.read(paths[0] / "benchmark.json"))
            replay.write(ref / "requests.json", [dict(r, prefill_ms=0.75) for r in rows])
            replay.write(ref / "bandwidth.json", [dict(case="cascadekv", backend="io_uring",
                         phase="all", read_bytes=123, ssd_gib_s=2, e2e_gib_s=1)])
            result = compare([ref, *paths])
            self.assertEqual([r["async_restore"] for r in result], [True, False, False])
            self.assertEqual([r["cascadekv_gain_pct"] for r in result], [None, 25, 25])
            old = root / "sync"
            shutil.copytree(ref, old)
            extra = engine["kv_transfer_config"]["kv_connector_extra_config"]
            extra["async_restore"] = False
            replay.write(old / "engine.json", engine)
            self.assertFalse(compare([old, *paths])[0]["async_restore"])
            with self.assertRaisesRegex(ValueError, "separately"):
                compare([ref, old])
            extra["async_restore"] = True
            engine["kv_transfer_config"]["kv_connector_extra_config"]["stage"] = "full"
            replay.write(ref / "engine.json", engine)
            with self.assertRaisesRegex(ValueError, "stage"):
                compare([ref, *paths])
            rows[0]["sha256"] = "other"
            replay.write(paths[0] / "requests.json", rows)
            with self.assertRaises(ValueError):
                compare(paths)


if __name__ == "__main__":
    unittest.main()
